"""SIDD-CC AYAR/TEST ölçümü: renk gürültüsü yolu (dal gercek-gurultu) eski ayara karşı.

30 çift (data/real_datasets/noise_split/, `python -m src.download_real_datasets noise_split`), dönüşümlü 15 AYAR / 15 TEST.
Renk gürültüsü eşiği AYAR yarısına bakılarak seçildi; TEST yarısı ayar bitene kadar hiç ölçülmedi.
'eski' = renk gürültüsü yolu kapalı (CHROMA_NOISE_THRESHOLD = sonsuz), 'yeni' = yayındaki eşik.
Çalıştırma:  python -m src.real_noise_split   ->  results/real_noise_split.csv, real_noise_split_summary.csv
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src import diagnosis, real_datasets as rd
from src.download_real_datasets import DEST

ROOT = Path(__file__).resolve().parents[1]
FOLDER = DEST / "noise_split"
OUT_CSV = ROOT / "results" / "real_noise_split.csv"
SUMMARY_CSV = ROOT / "results" / "real_noise_split_summary.csv"
CONFIGS = (("eski", float("inf")), ("yeni", None))  # None: yayındaki eşik


def read_manifest(folder=FOLDER):
    with open(Path(folder) / "manifest.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(folder=FOLDER, splits=("tune", "test")):
    """Her (yarı, ayar, çift, mod) için bir satır. Modül sabiti geçici değiştirilip geri konur."""
    published = diagnosis.CHROMA_NOISE_THRESHOLD
    rows = []
    try:
        for cfg, thr in CONFIGS:
            diagnosis.CHROMA_NOISE_THRESHOLD = published if thr is None else thr
            for m in read_manifest(folder):
                if m["split"] not in splits:
                    continue
                pid = m["pair_id"]
                d0, r0 = rd.read_rgb(Path(folder) / f"{pid}_degraded.png"), rd.read_rgb(Path(folder) / f"{pid}_reference.png")
                for mode in rd.MODES:
                    d, r = rd.prepare(d0, r0, mode)
                    row, _ = rd.evaluate_pair(d, r)
                    row.update(split=m["split"], cfg=cfg, pair_id=pid, mode=mode, chroma_noise=diagnosis.features(d)["chroma_noise"],
                               kind_correct=row["pred_kind"] == "gaussian_noise")
                    rows.append(row)
    finally:
        diagnosis.CHROMA_NOISE_THRESHOLD = published
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for (split, cfg, mode), g in df.groupby(["split", "cfg", "mode"]):
        k, n = int(g.kind_correct.sum()), len(g)
        lo, hi = rd.wilson_interval(k, n)
        out.append(dict(split=split, cfg=cfg, mode=mode, n=n, type_correct=k, type_accuracy=k / n, ci_low=lo, ci_high=hi,
                        gain_recipe=g.gain_recipe.mean(), gain_fixed_median3=g.gain_fixed_median3.mean(),
                        improved=int((g.gain_recipe > 0).sum())))
    return pd.DataFrame(out)


def main():
    df = run()
    s = summarize(df)
    OUT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    s.to_csv(SUMMARY_CSV, index=False)
    print(s.round(3).to_string(index=False))
    print(f"-> {OUT_CSV}, {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
