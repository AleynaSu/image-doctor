"""Sentetik bozulmalar: Gauss gürültüsü, tuz-biber, Gauss bulanıklığı.

Tüm fonksiyonlar RGB uint8 (H, W, 3) alır ve aynı biçimde döndürür.
Rastgele bozulmalar sabit seed ile tekrarlanabilirdir.
"""
import cv2
import numpy as np

# Şiddet düzeyleri (1=düşük, 2=orta, 3=yüksek)
SEVERITIES = {
    "gaussian_noise": {"param": "sigma", "levels": (10, 25, 50)},
    "salt_pepper": {"param": "amount", "levels": (0.02, 0.05, 0.10)},
    "gaussian_blur": {"param": "sigma", "levels": (1, 2, 4)},
    # (kontrast çarpanı, parlaklık çarpanı). Kodak24'te ölçüldü: kontrast (std) 47,6 -> 33/24/14,
    # ortalama parlaklık 106,7 -> 96/85/75, PSNR 22,8/17,7/14,6 dB.
    "low_contrast": {"param": "contrast,brightness", "levels": ((0.7, 0.9), (0.5, 0.8), (0.3, 0.7))},
}


def _check_rgb_uint8(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Görüntü uint8 np.ndarray olmalı")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Görüntü (H, W, 3) RGB olmalı")


def gaussian_noise(img, sigma, seed=0):
    """Her piksel/kanala N(0, sigma^2) eklenir; [0,255]'e kırpılıp yuvarlanır."""
    _check_rgb_uint8(img)
    if sigma < 0:
        raise ValueError("sigma >= 0 olmalı")
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def salt_pepper(img, amount, seed=0):
    """Piksellerin `amount` oranı bozulur; yarısı 255 (tuz), yarısı 0 (biber).

    Piksel konumu seçilir, üç kanal birlikte 0 veya 255 olur.
    """
    _check_rgb_uint8(img)
    if not 0 <= amount <= 1:
        raise ValueError("amount [0, 1] aralığında olmalı")
    rng = np.random.default_rng(seed)
    u = rng.random(img.shape[:2])
    out = img.copy()
    out[u < amount / 2] = 255
    out[(u >= amount / 2) & (u < amount)] = 0
    return out


def gaussian_blur(img, sigma):
    """Gauss bulanıklığı (çekirdek boyutu sigma'dan otomatik)."""
    _check_rgb_uint8(img)
    if sigma <= 0:
        raise ValueError("sigma > 0 olmalı")
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def low_contrast(img, contrast, brightness):
    """Kontrastı görüntü ortalamasına doğru sıkıştırır ve karartır.

    out = brightness*mu + contrast*(img - mu), mu = tüm piksellerin ortalaması.
    Gri düzey std'si `contrast` katına, ortalama `brightness` katına iner (kırpılma olmadıkça).
    """
    _check_rgb_uint8(img)
    if not 0 <= contrast <= 1:
        raise ValueError("contrast [0, 1] aralığında olmalı")
    if not 0 < brightness <= 1:
        raise ValueError("brightness (0, 1] aralığında olmalı")
    f = img.astype(np.float64)
    mu = f.mean()
    return np.clip(np.rint(brightness * mu + contrast * (f - mu)), 0, 255).astype(np.uint8)


def degrade(img, kind, level, seed=0):
    """kind: SEVERITIES anahtarı, level: 1, 2 veya 3."""
    if kind not in SEVERITIES:
        raise ValueError(f"Bilinmeyen bozulma: {kind}")
    if level not in (1, 2, 3):
        raise ValueError("level 1, 2 veya 3 olmalı")
    value = SEVERITIES[kind]["levels"][level - 1]
    if kind == "gaussian_noise":
        return gaussian_noise(img, value, seed)
    if kind == "salt_pepper":
        return salt_pepper(img, value, seed)
    if kind == "low_contrast":
        return low_contrast(img, *value)
    return gaussian_blur(img, value)


def _load_examples():
    from skimage import data

    out = {}
    for name in ("astronaut", "camera", "coffee", "chelsea"):
        im = getattr(data, name)()
        if im.ndim == 2:
            im = np.stack([im] * 3, axis=-1)
        out[name] = np.ascontiguousarray(im[..., :3]).astype(np.uint8)
    return out


def save_examples(out_dir="results/degraded_examples", csv_path="results/degradation_examples_metrics.csv"):
    """Örnek görüntüleri bozar; PNG, ızgara figürü ve metrik CSV'si kaydeder."""
    import csv
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src import metrics

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, clean in _load_examples().items():
        fig, axes = plt.subplots(len(SEVERITIES), 4, figsize=(12, 3 * len(SEVERITIES)))
        for ax_row, kind in zip(axes, SEVERITIES):
            ax_row[0].imshow(clean)
            ax_row[0].set_title("temiz")
            for lv in (1, 2, 3):
                deg = degrade(clean, kind, lv)
                cv2.imwrite(str(out / f"{name}_{kind}_L{lv}.png"), cv2.cvtColor(deg, cv2.COLOR_RGB2BGR))
                p, s = metrics.psnr(clean, deg), metrics.ssim(clean, deg)
                rows.append({
                    "image": name, "degradation": kind, "level": lv,
                    "param": SEVERITIES[kind]["param"], "value": SEVERITIES[kind]["levels"][lv - 1],
                    "psnr": round(p, 3), "ssim": round(s, 4),
                    "sharpness": round(metrics.sharpness(deg), 2),
                    "contrast": round(metrics.contrast(deg), 2),
                    "entropy": round(metrics.entropy(deg), 3),
                })
                ax_row[lv].imshow(deg)
                ax_row[lv].set_title(f"{kind} L{lv}\nPSNR {p:.1f} dB, SSIM {s:.3f}", fontsize=9)
        for ax in axes.ravel():
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{name}_grid.png", dpi=80)
        plt.close(fig)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    r = save_examples()
    print(f"{len(r)} satır yazıldı -> results/")
