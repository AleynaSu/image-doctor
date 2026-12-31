import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import compare as cp
from src import degradations as d
from src import diagnosis, methods
from src import metrics as m

INF = float("inf")
CROP = np.ascontiguousarray(data.astronaut()[:96, :96])


def L(image, kind, level, strategy, psnr, ssim=0.5):
    return dict(image=image, degradation=kind, level=level, strategy=strategy, psnr=psnr, ssim=ssim)


def test_summarize_hand_computed():
    rows = [
        # temiz: A'ya dokunulmadı (inf), B işlendi (30 dB)
        L("A", "clean", 0, "recipe", INF, 1.0), L("B", "clean", 0, "recipe", 30.0, 0.9),
        # gürültü: şiddet 1'de 20 ve 30, şiddet 2'de 10 ve 10
        L("A", "gaussian_noise", 1, "none", 20.0), L("B", "gaussian_noise", 1, "none", 30.0),
        L("A", "gaussian_noise", 2, "none", 10.0), L("B", "gaussian_noise", 2, "none", 10.0),
    ]
    s = cp.summarize(pd.DataFrame(rows))
    get = lambda k, lv, st: s[(s.degradation == k) & (s.level.astype(str) == str(lv)) & (s.strategy == st)].iloc[0]
    c = get("clean", 0, "recipe")
    assert c.psnr == pytest.approx(30.0) and c.n_untouched == 1 and c.n == 2 and c.ssim == pytest.approx(0.95)
    assert get("gaussian_noise", 1, "none").psnr == pytest.approx(25.0)
    assert get("gaussian_noise", "all", "none").psnr == pytest.approx(17.5)  # (20+30+10+10)/4
    assert get("ALL_DEGRADED", "all", "none").psnr == pytest.approx(17.5)  # temiz hariç


def test_oracle_rows_pick_highest_psnr_per_image_and_condition():
    res = pd.DataFrame([
        dict(image="A", degradation="x", level=1, method="none", param="-", psnr=10.0, ssim=0.1),
        dict(image="A", degradation="x", level=1, method="M", param="p=1", psnr=20.0, ssim=0.2),
        dict(image="A", degradation="x", level=1, method="M", param="p=2", psnr=25.0, ssim=0.3),
        dict(image="B", degradation="x", level=1, method="M", param="p=1", psnr=18.0, ssim=0.4),
        dict(image="B", degradation="x", level=1, method="M", param="p=2", psnr=12.0, ssim=0.5),
    ])
    o = cp.oracle_rows(res).set_index("image")
    assert (o.loc["A", "psnr"], o.loc["A", "ssim"], o.loc["A", "config"]) == (25.0, 0.3, "M p=2")
    assert (o.loc["B", "psnr"], o.loc["B", "config"]) == (18.0, "M p=1")


def test_true_label_rows_use_recipe_rule_for_true_label():
    res = pd.DataFrame([
        dict(image="A", degradation="salt_pepper", level=2, method="none", param="-", psnr=10.0, ssim=0.1),
        dict(image="A", degradation="salt_pepper", level=2, method="Medyan", param="ksize=3", psnr=30.0, ssim=0.8),
        dict(image="A", degradation="salt_pepper", level=2, method="Medyan", param="ksize=5", psnr=28.0, ssim=0.7),
    ])
    t = cp.true_label_rows(res).iloc[0]
    assert (t.psnr, t.config) == (30.0, "Medyan ksize=3")


def test_evaluate_image_structure_and_independent_values():
    rows = pd.DataFrame(cp.evaluate_image(CROP, "img", seed=0))
    assert len(diagnosis.CONDITIONS) == 13
    assert len(rows) == 13 * 3  # none, fixed_median3, recipe
    assert set(rows.strategy) == {"none", "fixed_median3", "recipe"}
    # temizde 'none' dokunulmamıştır
    assert np.isinf(rows[(rows.degradation == "clean") & (rows.strategy == "none")].psnr.iloc[0])
    # canlı sabit medyan = bağımsız hesap
    deg = d.degrade(CROP, "salt_pepper", 2, seed=0)
    exp = m.psnr(CROP, methods.median(deg, ksize=3))
    got = rows[(rows.degradation == "salt_pepper") & (rows.level == 2) & (rows.strategy == "fixed_median3")].psnr.iloc[0]
    assert got == pytest.approx(exp, abs=1e-9)
    # reçete satırlarında teşhis sütunları dolu
    rec = rows[rows.strategy == "recipe"]
    assert rec["diag_kind"].isin(diagnosis.KINDS).all()


def test_plot_writes_png(tmp_path):
    csv = cp.COMPARE_CSV
    if not csv.exists():
        pytest.skip("results/compare.csv yok")
    out = tmp_path / "c.png"
    cp.plot(pd.read_csv(csv), out, "not")
    assert out.exists() and out.stat().st_size > 20_000
