import numpy as np
import pytest
from skimage import data

from src import degradations as d
from src import metrics as m

ASTRONAUT = data.astronaut()


def flat(v, shape=(64, 64, 3)):
    return np.full(shape, v, dtype=np.uint8)


def test_psnr_identical_is_inf():
    assert m.psnr(ASTRONAUT, ASTRONAUT) == float("inf")


def test_psnr_known_value():
    # sabit fark 10 -> MSE=100 -> 10*log10(255^2/100) = 28.1308 dB
    assert m.psnr(flat(100), flat(110)) == pytest.approx(28.1308, abs=1e-3)


def test_psnr_symmetric():
    noisy = d.gaussian_noise(ASTRONAUT, 25)
    assert m.psnr(ASTRONAUT, noisy) == pytest.approx(m.psnr(noisy, ASTRONAUT))


def test_ssim_identical_is_one():
    assert m.ssim(ASTRONAUT, ASTRONAUT) == pytest.approx(1.0, abs=1e-9)


def test_ssim_drops_for_degraded():
    s = m.ssim(ASTRONAUT, d.gaussian_noise(ASTRONAUT, 50))
    print(f"\n  [SSIM σ=50] {s:.4f} (beklenen < 0.5)")
    assert 0 <= s < 0.5


def test_flat_image_has_zero_contrast_sharpness_entropy():
    g = flat(128)
    assert m.contrast(g) == 0
    assert m.sharpness(g) == 0
    assert m.entropy(g) == 0


def test_contrast_half_black_half_white():
    img = flat(0)
    img[:, 32:] = 255
    assert m.contrast(img) == pytest.approx(127.5, abs=1e-9)


def test_entropy_two_equal_levels_is_one_bit():
    img = flat(0)
    img[:, 32:] = 255
    assert m.entropy(img) == pytest.approx(1.0, abs=1e-9)


def test_entropy_uniform_random_near_8_bits():
    rng = np.random.default_rng(0)
    # R=G=B: gri çevrimde dağılım düzgün kalır (bağımsız kanallar çan eğrisine yaklaştırır)
    img = np.repeat(rng.integers(0, 256, (256, 256, 1), dtype=np.uint8), 3, axis=2)
    e = m.entropy(img)
    print(f"\n  [entropi rastgele] {e:.4f} (beklenen > 7.9, ≤ 8)")
    assert 7.9 < e <= 8.0


def test_sharpness_blur_lowers_noise_raises():
    s0 = m.sharpness(ASTRONAUT)
    assert m.sharpness(d.gaussian_blur(ASTRONAUT, 2)) < s0
    assert m.sharpness(d.gaussian_noise(ASTRONAUT, 25)) > s0


def test_contrast_reduced_by_compression_of_range():
    low = (ASTRONAUT.astype(np.float64) * 0.5 + 64).astype(np.uint8)
    assert m.contrast(low) == pytest.approx(0.5 * m.contrast(ASTRONAUT), rel=0.02)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        m.psnr(flat(0), flat(0, (32, 32, 3)))
    with pytest.raises(ValueError):
        m.ssim(ASTRONAUT.astype(np.float32), ASTRONAUT)
    with pytest.raises(ValueError):
        m.sharpness(ASTRONAUT[..., 0])
    with pytest.raises(ValueError):
        m.entropy(ASTRONAUT.astype(np.float64))
