import numpy as np
import pytest
from skimage import data

from src import degradations as d
from src import metrics

GRAY = np.full((128, 128, 3), 128, dtype=np.uint8)  # orta gri: kırpılma yok
ASTRONAUT = data.astronaut()


def report(name, measured, expected, tol):
    print(f"\n  [{name}] ölçülen={measured:.4f} beklenen={expected:.4f} tolerans=±{tol}")


# ---- Gauss gürültüsü ----
@pytest.mark.parametrize("sigma", [10, 25])  # 128±sigma, 5σ'dan uzakta kırpılır -> ihmal edilebilir
def test_gaussian_noise_std_matches_sigma(sigma):
    diff = d.gaussian_noise(GRAY, sigma).astype(float) - 128
    # yuvarlama varyansa 1/12 ekler; N=49152 örnekte std'nin standart hatası ~%0.3
    expected = np.sqrt(sigma**2 + 1 / 12)
    report(f"std sigma={sigma}", diff.std(), expected, "%2 göreli")
    assert diff.std() == pytest.approx(expected, rel=0.02)
    report(f"ortalama sigma={sigma}", diff.mean(), 0.0, 0.5)
    assert abs(diff.mean()) < 0.5


def test_gaussian_noise_seed():
    a, b = d.gaussian_noise(ASTRONAUT, 25, seed=1), d.gaussian_noise(ASTRONAUT, 25, seed=1)
    c = d.gaussian_noise(ASTRONAUT, 25, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_gaussian_noise_zero_sigma_is_identity():
    assert np.array_equal(d.gaussian_noise(ASTRONAUT, 0), ASTRONAUT)


# ---- Tuz-biber ----
@pytest.mark.parametrize("amount", [0.02, 0.05, 0.10])
def test_salt_pepper_fraction_and_balance(amount):
    out = d.salt_pepper(GRAY, amount)
    changed = (out != 128).any(axis=2)
    frac = changed.mean()
    # N=16384 piksel; p=0.10'da standart hata ~0.0023, tolerans ~4 SE
    report(f"bozulan oran amount={amount}", frac, amount, 0.01)
    assert frac == pytest.approx(amount, abs=0.01)
    # değişen her pikselin üç kanalı da aynı ve 0 ya da 255
    vals = out[changed]
    assert np.isin(vals, (0, 255)).all()
    assert (vals[:, 0:1] == vals).all()
    salt_share = (vals[:, 0] == 255).mean()
    report(f"tuz payı amount={amount}", salt_share, 0.5, 0.1)
    assert salt_share == pytest.approx(0.5, abs=0.1)


def test_salt_pepper_seed():
    assert np.array_equal(d.salt_pepper(ASTRONAUT, 0.05, 3), d.salt_pepper(ASTRONAUT, 0.05, 3))
    assert not np.array_equal(d.salt_pepper(ASTRONAUT, 0.05, 3), d.salt_pepper(ASTRONAUT, 0.05, 4))


# ---- Bulanıklık ----
def test_blur_reduces_sharpness_monotonically():
    s = [metrics.sharpness(ASTRONAUT)] + [
        metrics.sharpness(d.degrade(ASTRONAUT, "gaussian_blur", lv)) for lv in (1, 2, 3)
    ]
    print(f"\n  [keskinlik] temiz→L1→L2→L3 = {[round(x, 1) for x in s]}")
    assert s[0] > s[1] > s[2] > s[3]


def test_blur_keeps_flat_image():
    assert np.array_equal(d.gaussian_blur(GRAY, 4), GRAY)


# ---- Düşük kontrast / karanlık ----
def test_low_contrast_hand_computed_values():
    c, b = 0.5, 0.8
    # yarısı 50, yarısı 150: mu=100 -> 0.8*100 + 0.5*(±50) = 55 ve 105
    img = np.full((8, 8, 3), 50, dtype=np.uint8)
    img[:, 4:] = 150
    out = d.low_contrast(img, c, b)
    assert (out[:, :4] == 55).all() and (out[:, 4:] == 105).all()
    # sabit görüntü: sadece parlaklık çarpanı uygulanır -> 100*0.9 = 90
    assert (d.low_contrast(np.full((4, 4, 3), 100, np.uint8), 0.7, 0.9) == 90).all()


def test_low_contrast_identity():
    assert np.array_equal(d.low_contrast(ASTRONAUT, 1.0, 1.0), ASTRONAUT)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_low_contrast_scales_std_and_mean(level):
    c, b = d.SEVERITIES["low_contrast"]["levels"][level - 1]
    out = d.degrade(ASTRONAUT, "low_contrast", level)
    s0, s1 = metrics.contrast(ASTRONAUT), metrics.contrast(out)
    m0, m1 = ASTRONAUT.mean(), out.mean()
    # b>c olduğundan kırpılma yok; std oranı c'ye, ortalama oranı b'ye eşit olmalı (yuvarlama payı)
    report(f"std oranı L{level}", s1 / s0, c, "%1 göreli")
    assert s1 / s0 == pytest.approx(c, rel=0.01)
    report(f"ortalama L{level}", m1, b * m0, 0.5)
    assert m1 == pytest.approx(b * m0, abs=0.5)


def test_low_contrast_levels_get_darker_and_flatter():
    s = [metrics.contrast(ASTRONAUT)] + [metrics.contrast(d.degrade(ASTRONAUT, "low_contrast", lv)) for lv in (1, 2, 3)]
    mn = [ASTRONAUT.mean()] + [d.degrade(ASTRONAUT, "low_contrast", lv).mean() for lv in (1, 2, 3)]
    print(f"\n  [kontrast std] {[round(x, 1) for x in s]}  [ortalama] {[round(x, 1) for x in mn]}")
    assert s[0] > s[1] > s[2] > s[3]
    assert mn[0] > mn[1] > mn[2] > mn[3]


def test_low_contrast_is_deterministic_without_seed():
    assert np.array_equal(d.degrade(ASTRONAUT, "low_contrast", 2, seed=1), d.degrade(ASTRONAUT, "low_contrast", 2, seed=9))


# ---- Genel ----
@pytest.mark.parametrize("kind", list(d.SEVERITIES))
def test_psnr_decreases_with_level(kind):
    p = [metrics.psnr(ASTRONAUT, d.degrade(ASTRONAUT, kind, lv)) for lv in (1, 2, 3)]
    print(f"\n  [PSNR {kind}] L1,L2,L3 = {[round(x, 2) for x in p]}")
    assert p[0] > p[1] > p[2]


@pytest.mark.parametrize("kind", list(d.SEVERITIES))
def test_output_dtype_shape_and_input_untouched(kind):
    before = ASTRONAUT.copy()
    out = d.degrade(ASTRONAUT, kind, 2)
    assert out.dtype == np.uint8 and out.shape == ASTRONAUT.shape
    assert np.array_equal(ASTRONAUT, before)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        d.gaussian_noise(ASTRONAUT.astype(np.float32), 10)
    with pytest.raises(ValueError):
        d.gaussian_blur(ASTRONAUT[..., 0], 2)
    with pytest.raises(ValueError):
        d.degrade(ASTRONAUT, "bilinmeyen", 1)
    with pytest.raises(ValueError):
        d.degrade(ASTRONAUT, "salt_pepper", 4)
    with pytest.raises(ValueError):
        d.salt_pepper(ASTRONAUT, 1.5)
    with pytest.raises(ValueError):
        d.low_contrast(ASTRONAUT, 1.5, 0.9)
    with pytest.raises(ValueError):
        d.low_contrast(ASTRONAUT, 0.5, 0)
