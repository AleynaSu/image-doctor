"""Deney: temiz görüntü x bozulma x şiddet x (yöntem, parametre) -> PSNR/SSIM.

Çalıştırma:  python -m src.experiments
Çıktılar:    results/experiment_results.csv, results/experiment_summary.csv
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import degradations, methods, metrics

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_CSV = ROOT / "results" / "experiment_results.csv"
SUMMARY_CSV = ROOT / "results" / "experiment_summary.csv"

# Her yöntem için (düşük, varsayılan, yüksek) ana parametre değerleri.
# Medyan'da varsayılan ksize=3 izin verilen en küçük değer olduğundan 3/5/7 alındı.
# Bilateral'a 150 eklendi: gürültü L3'te en iyi sigma_color 100 ızgara sınırındaydı.
GRID = {
    "Gauss": (0.5, 1.0, 2.0),
    "Medyan": (3, 5, 7),
    "Bilateral": (25.0, 50.0, 100.0, 150.0),
    "CLAHE": (1.0, 2.0, 4.0),
    "Gamma": (0.5, 0.7, 1.5),
    "Unsharp mask": (0.5, 1.0, 2.0),
}
KINDS = tuple(degradations.SEVERITIES)
LEVELS = (1, 2, 3)
COLUMNS = ["image", "degradation", "level", "method", "param", "psnr", "ssim"]


def load_clean_images(clean_dir=CLEAN_DIR):
    paths = sorted(Path(clean_dir).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"{clean_dir} içinde PNG yok")
    return paths


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Okunamadı: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def evaluate_image(clean, name, seed):
    """Tek görüntü için tüm bozulma x şiddet x (yöntem, parametre) satırları."""
    rows = []
    for kind in KINDS:
        for level in LEVELS:
            deg = degradations.degrade(clean, kind, level, seed=seed)
            candidates = [("none", "-", deg)]
            for method, values in GRID.items():
                spec = methods.METHODS[method]
                for v in values:
                    out = spec["fn"](deg, **{spec["param"]: v})
                    candidates.append((method, f"{spec['param']}={v:g}", out))
            for method, param, out in candidates:
                rows.append({
                    "image": name, "degradation": kind, "level": level,
                    "method": method, "param": param,
                    "psnr": metrics.psnr(clean, out), "ssim": metrics.ssim(clean, out),
                })
    return rows


def _worker(args):
    path, seed = args
    return evaluate_image(read_rgb(path), Path(path).stem, seed)


def run(clean_dir=CLEAN_DIR, out_csv=RESULTS_CSV, workers=None):
    """Tüm deneyi çalıştırır; (DataFrame, geçen süre sn) döndürür. Seed = görüntü sırası."""
    paths = load_clean_images(clean_dir)
    jobs = [(str(p), i) for i, p in enumerate(paths)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        chunks = list(ex.map(_worker, jobs))
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame([r for chunk in chunks for r in chunk], columns=COLUMNS)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.4f")
    return df, elapsed


def summarize(df):
    """Her bozulma x şiddet için: referans, en iyi (yöntem+parametre), tek sabit yapılandırma, görüntü başına en iyi.

    Tek sabit yapılandırma: 9 koşulun tamamında ortalama PSNR'ı en yüksek olan (yöntem, parametre).
    'none' adaylardan hariçtir, ayrı sütun olarak gösterilir.
    """
    df = df.copy()
    df["config"] = np.where(df["method"] == "none", "none", df["method"] + " " + df["param"])
    treated = df[df["config"] != "none"]
    fixed_cfg = treated.groupby("config")["psnr"].mean().idxmax()

    rows = []
    for (kind, level), g in df.groupby(["degradation", "level"], sort=False):
        mean_by_cfg = g.groupby("config")["psnr"].mean()
        best_cfg = mean_by_cfg.drop("none").idxmax()
        per_image_best = g[g["config"] != "none"].groupby("image")["psnr"].max().mean()
        rows.append({
            "degradation": kind, "level": level,
            "none_psnr": mean_by_cfg["none"],
            "best_config": best_cfg, "best_psnr": mean_by_cfg[best_cfg],
            "fixed_config": fixed_cfg, "fixed_psnr": mean_by_cfg[fixed_cfg],
            "oracle_per_image_psnr": per_image_best,
        })
    s = pd.DataFrame(rows)
    s["best_gain_db"] = s["best_psnr"] - s["none_psnr"]
    s["fixed_gain_db"] = s["fixed_psnr"] - s["none_psnr"]
    s["oracle_gain_db"] = s["oracle_per_image_psnr"] - s["none_psnr"]
    return s, fixed_cfg


def main():
    df, elapsed = run()
    print(f"{len(df)} satır, {df['image'].nunique()} görüntü, süre: {elapsed:.1f} sn -> {RESULTS_CSV}")
    s, fixed_cfg = summarize(df)
    s.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(f"\nTek sabit yapılandırma (9 koşulda ortalama PSNR'ı en yüksek): {fixed_cfg}\n")
    print(s.round(2).to_string(index=False))
    print(f"\nÖzet -> {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
