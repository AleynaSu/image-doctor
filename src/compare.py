"""Strateji karşılaştırması (Kodak24): hiçbir şey / tek sabit yöntem / reçete / oracle.

- none:          bozulmuş görüntü olduğu gibi
- fixed_median3: her görüntüye medyan k=3
- recipe:        GERÇEK ETİKET DEĞİL, teşhisin çıktısına göre reçete (src.recipe.apply_recipe)
- oracle:        her görüntü için deneydeki en yüksek PSNR'lı (yöntem, parametre) (results/experiment_results.csv)

Çalıştırma:  python -m src.compare
Çıktılar:    results/compare.csv, results/compare.png, results/compare_per_image.csv
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import degradations, diagnosis, experiments as ex, methods, metrics, recipe

STRATEGIES = ("none", "fixed_median3", "recipe", "oracle")
# recipe_true_label: aynı kurallar ama GERÇEK etiketle uygulanır (teşhis hatasının maliyetini ölçmek için; grafikte yok)
ALL_STRATEGIES = STRATEGIES + ("recipe_true_label",)
RES = ex.ROOT / "results"
COMPARE_CSV = RES / "compare.csv"
COMPARE_PNG = RES / "compare.png"
PER_IMAGE_CSV = RES / "compare_per_image.csv"


def _row(name, kind, level, strategy, clean, out, **extra):
    untouched = out is clean
    return {
        "image": name, "degradation": kind, "level": level, "strategy": strategy,
        "psnr": float("inf") if untouched else metrics.psnr(clean, out),
        "ssim": 1.0 if untouched else metrics.ssim(clean, out),
        **extra,
    }


def evaluate_image(clean, name, seed):
    """Temiz + 12 bozulma koşulu için none / fixed_median3 / recipe satırları (oracle sonra eklenir)."""
    rows = []
    for kind, level in diagnosis.CONDITIONS:
        img = clean if kind == "clean" else degradations.degrade(clean, kind, level, seed=seed)
        # PSNR/SSIM temiz görüntüye göre; img is clean ise "dokunulmadı" bayrağı için kopya karşılaştırması
        base = clean
        rows.append(_row(name, kind, level, "none", base, base if kind == "clean" else img))
        rows.append(_row(name, kind, level, "fixed_median3", base, methods.median(img, ksize=3)))
        out, (pk, pl), rule = recipe.apply_recipe(img)
        out_for_metric = base if (kind == "clean" and rule is None) else out
        cfg = "-" if rule is None else f"{rule.method} {rule.param}={rule.value:g}"
        rows.append(_row(name, kind, level, "recipe", base, out_for_metric,
                         diag_kind=pk, diag_level=pl, config=cfg))
    return rows


def _worker(args):
    path, seed = args
    return evaluate_image(ex.read_rgb(path), Path(path).stem, seed)


def oracle_rows(results):
    """Deney tablosundan görüntü x koşul başına en yüksek PSNR'lı satır; temiz için dokunulmamış."""
    idx = results.groupby(["image", "degradation", "level"])["psnr"].idxmax()
    best = results.loc[idx, ["image", "degradation", "level", "psnr", "ssim", "method", "param"]].copy()
    best["strategy"] = "oracle"
    best["config"] = np.where(best["method"] == "none", "-", best["method"] + " " + best["param"])
    return best.drop(columns=["method", "param"])


def true_label_rows(results):
    """Reçete kurallarını gerçek (tür, şiddet) etiketiyle uygular; değerler deney tablosundan okunur."""
    out = []
    for (kind, level), g in results.groupby(["degradation", "level"]):
        rule = recipe.prescribe(kind, level)
        if rule is None:
            sel, cfg = g[g.method == "none"], "-"
        else:
            param = f"{rule.param}={rule.value:g}"
            sel, cfg = g[(g.method == rule.method) & (g.param == param)], f"{rule.method} {param}"
        sel = sel[["image", "degradation", "level", "psnr", "ssim"]].assign(strategy="recipe_true_label", config=cfg)
        out.append(sel)
    return pd.concat(out, ignore_index=True)


def summarize(long):
    """Koşul x strateji tablosu + tür ve genel ortalamalar. Sonsuz PSNR (dokunulmamış) ortalamaya girmez."""

    def agg(g):
        finite = g["psnr"][np.isfinite(g["psnr"])]
        return {"psnr": float(finite.mean()) if len(finite) else float("nan"),
                "ssim": float(g["ssim"].mean()), "n": len(g),
                "n_untouched": int((~np.isfinite(g["psnr"])).sum())}

    rows = []
    for kind, level in diagnosis.CONDITIONS:
        for s in ALL_STRATEGIES:
            g = long[(long.degradation == kind) & (long.level == level) & (long.strategy == s)]
            rows.append({"degradation": kind, "level": level, "strategy": s, **agg(g)})
    deg = long[long.degradation != "clean"]
    for kind in degradations.SEVERITIES:
        for s in ALL_STRATEGIES:
            rows.append({"degradation": kind, "level": "all", "strategy": s,
                         **agg(deg[(deg.degradation == kind) & (deg.strategy == s)])})
    for s in ALL_STRATEGIES:
        rows.append({"degradation": "ALL_DEGRADED", "level": "all", "strategy": s, **agg(deg[deg.strategy == s])})
    return pd.DataFrame(rows)


def run(clean_dir=ex.CLEAN_DIR, results_csv=ex.RESULTS_CSV, workers=None):
    paths = ex.load_clean_images(clean_dir)
    jobs = [(str(p), i) for i, p in enumerate(paths)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        live = pd.DataFrame([r for chunk in pool.map(_worker, jobs) for r in chunk])
    results = pd.read_csv(results_csv)

    # tutarlılık: canlı medyan sonucu, deneydeki Medyan ksize=3 satırıyla aynı olmalı (aynı görüntü, aynı seed)
    chk = results[(results.method == "Medyan") & (results.param == "ksize=3")]
    m = live[live.strategy == "fixed_median3"].merge(chk, on=["image", "degradation", "level"], suffixes=("", "_ex"))
    assert len(m) == len(chk) and np.allclose(m.psnr, m.psnr_ex, atol=1e-6), "deney ile canlı medyan uyuşmuyor"

    orc = oracle_rows(results)
    clean_orc = live[live.degradation == "clean"][["image", "degradation", "level"]].drop_duplicates().assign(
        strategy="oracle", psnr=float("inf"), ssim=1.0, config="-")
    tl = true_label_rows(results)
    clean_tl = clean_orc.assign(strategy="recipe_true_label")  # temiz + doğru etiket -> dokunulmaz
    long = pd.concat([live, orc, clean_orc, tl, clean_tl], ignore_index=True)
    return long


def plot(summary, out_png, footnote=""):
    """Küçük çoklu çubuk grafik: bozulma türü başına bir panel, x = şiddet, 4 strateji."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"none": "#257de0", "fixed_median3": "#f47230", "recipe": "#00b894", "oracle": "#f2a600"}
    labels = {"none": "Hiçbir şey", "fixed_median3": "Sabit: medyan k=3", "recipe": "Reçete (teşhisle)", "oracle": "Oracle"}
    titles = {"gaussian_noise": "Gauss gürültüsü", "salt_pepper": "Tuz-biber",
              "gaussian_blur": "Gauss bulanıklığı", "low_contrast": "Düşük kontrast / karanlık"}
    ink, ink2, grid, surface = "#191919", "#666666", "#e6e6e6", "#ffffff"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), sharey=True, facecolor=surface)
    w = 0.2
    for ax, kind in zip(axes.ravel(), titles):
        ax.set_facecolor(surface)
        for j, s in enumerate(STRATEGIES):
            # level sütunu "all" içerdiği için CSV'den okununca metin olur; metin olarak karşılaştır
            vals = [summary[(summary.degradation == kind) & (summary.level.astype(str) == str(lv))
                            & (summary.strategy == s)]["psnr"].iloc[0] for lv in (1, 2, 3)]
            x = np.arange(3) + (j - 1.5) * w
            bars = ax.bar(x, vals, w * 0.9, color=colors[s], edgecolor=surface, linewidth=1.5,
                          label=labels[s] if kind == "gaussian_noise" else None)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=8, color=ink)
        ax.set_title(titles[kind], loc="left", fontsize=12, color=ink)
        ax.set_xticks(range(3), ["Şiddet 1", "Şiddet 2", "Şiddet 3"], color=ink2)
        ax.set_ylim(0, 38)
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(ink2)
        ax.tick_params(axis="y", colors=ink2, length=0)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ortalama PSNR (dB), Kodak24", color=ink2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.965), labelcolor=ink, fontsize=10)
    fig.suptitle("Strateji karşılaştırması: hiçbir şey, sabit yöntem, reçete, oracle", x=0.01, ha="left",
                 fontsize=14, color=ink, y=0.995)
    fig.text(0.01, 0.005, footnote, fontsize=8.5, color=ink2, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out_png, dpi=110, facecolor=surface)
    plt.close(fig)


def main():
    import time

    t0 = time.perf_counter()
    long = run()
    elapsed = time.perf_counter() - t0
    summary = summarize(long)
    long.to_csv(PER_IMAGE_CSV, index=False, float_format="%.4f")
    summary.to_csv(COMPARE_CSV, index=False, float_format="%.4f")

    clean = summary[(summary.degradation == "clean") & (summary.strategy == "recipe")].iloc[0]
    foot = (f"Eşikler ve kurallar aynı 24 görüntüden türetildi (iyimser). Temiz görüntüler: reçete "
            f"{int(clean.n_untouched)}/{int(clean.n)} tanesine dokunmadı. Kaynak: results/compare.csv")
    plot(summary, COMPARE_PNG, foot)

    pd.set_option("display.width", 200)
    t = summary.copy()
    t["level"] = t["level"].astype(str)
    piv = t.pivot_table(index=["degradation", "level"], columns="strategy", values="psnr", sort=False)[list(STRATEGIES)]
    print(f"süre: {elapsed:.1f} sn, {len(long)} satır\n\nOrtalama PSNR (dB):")
    print(piv.round(2).to_string())
    piv2 = t.pivot_table(index=["degradation", "level"], columns="strategy", values="ssim", sort=False)[list(STRATEGIES)]
    print("\nOrtalama SSIM:")
    print(piv2.round(3).to_string())
    print("\nTemiz görüntüler (dokunulmayan sayısı / 24, dokunulanlarda ort. PSNR):")
    print(t[t.degradation == "clean"][["strategy", "psnr", "ssim", "n_untouched"]].round(3).to_string(index=False))
    print(f"\n-> {COMPARE_CSV}, {COMPARE_PNG}, {PER_IMAGE_CSV}")


if __name__ == "__main__":
    main()
