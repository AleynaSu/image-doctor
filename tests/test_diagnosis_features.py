import numpy as np
import pytest
from skimage import data

from src import degradations as d
from src import diagnosis as dg

ASTRONAUT = data.astronaut()
GRAY128 = np.full((128, 128, 3), 128, dtype=np.uint8)


def show(name, **vals):
    print(f"\n  [{name}] " + ", ".join(f"{k}={v:.4f}" for k, v in vals.items()))


def test_flat_image_features():
    f = dg.features(GRAY128)
    assert f["noise_sigma"] == 0 and f["impulse_ratio"] == 0 and f["impulse_ext_ratio"] == 0
    assert f["contrast_std"] == 0 and f["dyn_range"] == 0 and f["brightness"] == 128
    assert f["blur_ratio"] == 1.0  # düz görüntüde bilgi yok -> 1 (kural)


def test_noise_sigma_matches_gray_noise_std():
    # RGB kanallarına bağımsız N(0,σ²) -> gri düzey std = σ*sqrt(0.299²+0.587²+0.114²) = 0,6686σ
    sigma = 20
    img = d.gaussian_noise(GRAY128, sigma, seed=0)
    expected = sigma * np.sqrt(0.299**2 + 0.587**2 + 0.114**2)
    est = dg.noise_sigma(img)
    show("Immerkær", ölçülen=est, beklenen=expected)
    assert est == pytest.approx(expected, rel=0.03)


def test_impulse_ratios_match_salt_pepper_amount():
    img = d.salt_pepper(GRAY128, 0.05, seed=0)
    r, re = dg.impulse_ratio(img), dg.impulse_extreme_ratio(img)
    show("dürtü oranı (5%)", impulse=r, impulse_ext=re)
    assert r == pytest.approx(0.05, abs=0.01)
    assert re == pytest.approx(0.05, abs=0.01)


def test_impulse_extreme_ignores_non_extreme_outliers():
    img = GRAY128.copy()
    img[10:20, 10:20] = 250  # uç değil (255 değil), ama 3x3 medyandan sapıyor? tek tek değil, blok
    img[40, 40] = (250, 250, 250)  # tek piksel: medyandan 122 sapar ama 255 değil
    assert dg.impulse_ratio(img) > 0
    assert dg.impulse_extreme_ratio(img) == 0


def test_blur_ratio_increases_with_blur():
    r = [dg.blur_ratio(ASTRONAUT)] + [dg.blur_ratio(d.degrade(ASTRONAUT, "gaussian_blur", lv)) for lv in (1, 2, 3)]
    print(f"\n  [blur_ratio] temiz,L1,L2,L3 = {[round(x, 3) for x in r]}")
    assert r[0] < r[1] < r[2] < r[3] <= 1.0


def test_contrast_brightness_range_two_valued():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, 32:] = 255
    f = dg.features(img)
    assert f["contrast_std"] == pytest.approx(127.5, abs=1e-9)
    assert f["brightness"] == pytest.approx(127.5, abs=1e-9)
    assert f["dyn_range"] == 255


def test_low_contrast_lowers_dynamic_range_and_std():
    f0, f1 = dg.features(ASTRONAUT), dg.features(d.degrade(ASTRONAUT, "low_contrast", 2))
    show("dyn_range", temiz=f0["dyn_range"], lc2=f1["dyn_range"])
    assert f1["dyn_range"] < 0.6 * f0["dyn_range"]
    assert f1["contrast_std"] == pytest.approx(0.5 * f0["contrast_std"], rel=0.02)


def test_features_do_not_modify_input_and_validate():
    before = ASTRONAUT.copy()
    dg.features(ASTRONAUT)
    assert np.array_equal(before, ASTRONAUT)
    with pytest.raises(ValueError):
        dg.features(ASTRONAUT.astype(np.float32))
    with pytest.raises(ValueError):
        dg.noise_sigma(ASTRONAUT[..., 0])


# ---- renk gürültüsü (Cr/Cb Immerkær): gerçek kamera gürültüsü için ek özellik ----
def test_chroma_noise_zero_for_flat_and_gray_images():
    from skimage import data
    gray = np.stack([data.camera()] * 3, axis=-1)  # R=G=B: Cr ve Cb sabit
    assert dg.chroma_noise(GRAY128) == 0
    assert dg.chroma_noise(gray) == pytest.approx(0, abs=0.05)


def test_chroma_noise_matches_analytic_value_for_independent_rgb_noise():
    # Bağımsız N(0,σ²) RGB gürültüsü: Cr = 0,713(R-Y) -> std σ·0,713·sqrt(0,701²+0,587²+0,114²) = 0,6522σ,
    #                                  Cb = 0,564(B-Y) -> std σ·0,564·sqrt(0,299²+0,587²+0,886²) = 0,6228σ; ortalama 0,6375σ.
    sigma = 20
    est = dg.chroma_noise(d.gaussian_noise(GRAY128, sigma, seed=0))
    expected = 0.6375 * sigma
    show("renk gürültüsü", ölçülen=est, beklenen=expected)
    assert est == pytest.approx(expected, rel=0.05)


def test_chroma_noise_sees_color_noise_that_luma_estimate_misses():
    import cv2
    from skimage import data
    gray = np.stack([data.camera()] * 3, axis=-1)
    ycc = cv2.cvtColor(gray, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    rng = np.random.default_rng(0)
    ycc[..., 1:] += rng.normal(0, 3, ycc[..., 1:].shape)  # yalnızca renk kanallarında gürültü
    noisy = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    f = dg.features(noisy)
    show("renk gürültüsü yalnızca renkte", noise_sigma=f["noise_sigma"], chroma_noise=f["chroma_noise"])
    assert f["noise_sigma"] < dg.THRESHOLDS["noise_sigma"][0]  # parlaklık tahmini eşiğin altında
    assert f["chroma_noise"] >= dg.CHROMA_NOISE_THRESHOLD
    assert dg.diagnose_features(f) == ("gaussian_noise", 1)


def test_chroma_noise_stays_below_threshold_on_natural_images_and_other_degradations():
    from skimage import data
    for name in ("astronaut", "coffee", "chelsea", "rocket"):  # renkli doğal görüntüler (ölçülen en büyük: 1,05)
        img = getattr(data, name)()[..., :3]
        assert dg.chroma_noise(img) < dg.CHROMA_NOISE_THRESHOLD, name
        for kind in ("gaussian_blur", "low_contrast"):
            for lv in (1, 2, 3):
                assert dg.chroma_noise(d.degrade(img, kind, lv)) < dg.CHROMA_NOISE_THRESHOLD, (name, kind, lv)
    # sentetik Gauss gürültüsü (σ=10): analitik 0,6375·10 = 6,4; kırpma nedeniyle biraz düşük, eşiğin çok üstünde
    assert dg.chroma_noise(d.degrade(data.astronaut(), "gaussian_noise", 1)) == pytest.approx(6.4, rel=0.1)
