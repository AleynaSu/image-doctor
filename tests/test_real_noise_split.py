"""SIDD-CC AYAR/TEST ölçümü (src/real_noise_split.py): gerçek veri gerekmez, renk gürültülü sentetik çift üretilir."""
import csv

import cv2
import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import diagnosis, real_noise_split as rns

CAMERA = np.stack([data.camera()] * 3, axis=-1)


def color_noisy():
    ycc = cv2.cvtColor(CAMERA, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    ycc[..., 1:] += np.random.default_rng(0).normal(0, 3, ycc[..., 1:].shape)  # yalnızca renk gürültüsü
    return cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def write(path, img):
    assert cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


@pytest.fixture()
def folder(tmp_path):
    rows = []
    for i, split in enumerate(("tune", "test", "tune", "test")):
        pid = f"p{i}"
        write(tmp_path / f"{pid}_degraded.png", color_noisy())
        write(tmp_path / f"{pid}_reference.png", CAMERA)
        rows.append(dict(dataset="noise_split", pair_id=pid, expected_kind="gaussian_noise", split=split))
    with open(tmp_path / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_run_compares_old_and_new_and_restores_threshold(folder):
    before = diagnosis.CHROMA_NOISE_THRESHOLD
    df = rns.run(folder, splits=("test",))
    assert diagnosis.CHROMA_NOISE_THRESHOLD == before  # geçici değişiklik geri alındı
    assert set(df.split) == {"test"} and set(df.cfg) == {"eski", "yeni"} and set(df["mode"]) == {"resize", "crop"}
    assert len(df) == 2 * 2 * 2  # 2 çift x 2 ayar x 2 mod
    assert df[df.cfg == "yeni"].kind_correct.all()  # renk gürültüsü yolu bulur
    assert not df[df.cfg == "eski"].kind_correct.any()  # eski ayarda parlaklık tahmini 6,16'nın altında kalır
    assert df[df.cfg == "yeni"].config.str.startswith("Bilateral").all()  # gürültü kuralı uygulandı (şiddet 1: σc=50)
    assert not df[df.cfg == "eski"].config.str.startswith("Bilateral").any()


def test_run_restores_threshold_even_on_error(folder):
    (folder / "p1_degraded.png").write_bytes(b"bozuk")
    before = diagnosis.CHROMA_NOISE_THRESHOLD
    with pytest.raises(Exception):
        rns.run(folder, splits=("test",))
    assert diagnosis.CHROMA_NOISE_THRESHOLD == before


def test_summarize_counts_and_intervals():
    df = pd.DataFrame({"split": "test", "cfg": "yeni", "mode": "resize", "kind_correct": [True, True, False, False],
                       "gain_recipe": [2.0, 4.0, -2.0, 0.0], "gain_fixed_median3": [1.0, 1.0, 1.0, 1.0]})
    s = rns.summarize(df).iloc[0]
    assert (s.n, s.type_correct, s.type_accuracy, s.improved) == (4, 2, 0.5, 2)
    assert s.gain_recipe == pytest.approx(1.0) and s.gain_fixed_median3 == pytest.approx(1.0)
    assert 0 < s.ci_low < 0.5 < s.ci_high < 1  # Wilson aralığı (n=4, k=2): yaklaşık 0,15–0,85


def test_split_is_balanced_and_alternating_in_published_manifest():
    """Gerçek veri yoksa atlanır; varsa 30 çift, 15/15 ve sahne tekrarı yok."""
    if not (rns.FOLDER / "manifest.csv").exists():
        pytest.skip("data/real_datasets/noise_split yok (python -m src.download_real_datasets noise_split)")
    m = rns.read_manifest()
    assert len(m) == 30 and sum(r["split"] == "tune" for r in m) == 15 and sum(r["split"] == "test" for r in m) == 15
    scenes = [r["source_degraded"].split("/")[-2] for r in m]
    assert len(set(scenes)) == 30
