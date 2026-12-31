import cv2
import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import degradations as d
from src import experiments as ex
from src import metrics as m

CROP = np.ascontiguousarray(data.astronaut()[:96, :96])
ROWS_PER_IMAGE = len(ex.KINDS) * len(ex.LEVELS) * (1 + sum(len(v) for v in ex.GRID.values()))


def test_row_count_and_structure():
    df = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=0))
    assert list(df.columns) == ex.COLUMNS
    # 4 bozulma x 3 şiddet x (1 referans + 6 yöntemin parametre sayısı toplamı)
    assert len(ex.GRID) == 6 and len(ex.KINDS) == 4
    assert ROWS_PER_IMAGE == 4 * 3 * (1 + 3 + 3 + 4 + 3 + 3 + 3) == 240  # Bilateral 4, diğerleri 3
    assert len(df) == ROWS_PER_IMAGE
    assert (df["method"] == "none").sum() == 12
    for method, values in ex.GRID.items():
        assert df[df.method == method]["param"].nunique() == len(values)
    assert ex.GRID["Bilateral"] == (25.0, 50.0, 100.0, 150.0)


def test_none_row_equals_independent_psnr_ssim():
    df = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=5))
    row = df[(df.degradation == "gaussian_noise") & (df.level == 2) & (df.method == "none")].iloc[0]
    deg = d.gaussian_noise(CROP, 25, seed=5)
    assert row.psnr == pytest.approx(m.psnr(CROP, deg), abs=1e-9)
    assert row.ssim == pytest.approx(m.ssim(CROP, deg), abs=1e-9)


def test_method_row_equals_independent_computation():
    from src import methods

    df = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=0))
    row = df[(df.degradation == "salt_pepper") & (df.level == 3) &
             (df.method == "Medyan") & (df.param == "ksize=5")].iloc[0]
    out = methods.median(d.salt_pepper(CROP, 0.10, seed=0), ksize=5)
    assert row.psnr == pytest.approx(m.psnr(CROP, out), abs=1e-9)


def test_deterministic_and_seed_matters():
    a = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=1))
    b = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=1))
    c = pd.DataFrame(ex.evaluate_image(CROP, "img", seed=2))
    pd.testing.assert_frame_equal(a, b)
    assert not a["psnr"].equals(c["psnr"])


def test_summarize_hand_computed():
    rows = []

    def add(img, level, cfg, psnr):
        method, param = ("none", "-") if cfg == "none" else cfg.split(" ")
        rows.append(dict(image=img, degradation="x", level=level, method=method, param=param, psnr=psnr, ssim=0.5))

    # koşul 1
    for cfg, a, b in [("none", 10, 10), ("M a=1", 20, 40), ("M a=2", 30, 20)]:
        add("A", 1, cfg, a); add("B", 1, cfg, b)
    # koşul 2
    for cfg, a, b in [("none", 10, 10), ("M a=1", 10, 10), ("M a=2", 20, 20)]:
        add("A", 2, cfg, a); add("B", 2, cfg, b)

    s, fixed = ex.summarize(pd.DataFrame(rows))
    assert fixed == "M a=2"  # genel ortalama: M a=1 -> 20, M a=2 -> 22,5
    c1, c2 = s.iloc[0], s.iloc[1]
    assert (c1.none_psnr, c1.best_config, c1.best_psnr) == (10, "M a=1", 30)
    assert (c1.fixed_psnr, c1.oracle_per_image_psnr) == (25, 35)
    assert (c1.best_gain_db, c1.fixed_gain_db, c1.oracle_gain_db) == (20, 15, 25)
    assert (c2.best_config, c2.best_psnr, c2.fixed_psnr, c2.oracle_per_image_psnr) == ("M a=2", 20, 20, 20)


def test_run_end_to_end_small(tmp_path):
    src = tmp_path / "clean"
    src.mkdir()
    for i, crop in enumerate([CROP, np.ascontiguousarray(data.astronaut()[100:196, 100:196])]):
        cv2.imwrite(str(src / f"im{i}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    out = tmp_path / "res.csv"
    df, elapsed = ex.run(src, out, workers=2)
    assert out.exists() and elapsed > 0
    assert len(df) == 2 * ROWS_PER_IMAGE
    assert sorted(df["image"].unique()) == ["im0", "im1"]
    assert np.isfinite(df["psnr"]).all() and df["ssim"].between(-1, 1).all()
    pd.testing.assert_frame_equal(pd.read_csv(out), df.round(4), check_dtype=False, atol=1e-3)


def test_missing_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.load_clean_images(tmp_path)
