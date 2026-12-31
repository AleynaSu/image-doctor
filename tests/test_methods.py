"""Yöntem testleri. Şimdilik yalnızca yönsel kontroller (>, <); sayısal marjlar ölçümlere göre belirlenecek.
Ölçülen değerler `pytest -s` ile yazdırılır."""
import cv2
import numpy as np
import pytest
from skimage import data

from src import degradations as d
from src import methods as me
from src import metrics as m

CLEAN = data.astronaut()
FNS = {name: spec["fn"] for name, spec in me.METHODS.items()}


def show(name, **vals):
    print(f"\n  [{name}] " + ", ".join(f"{k}={v:.4f}" for k, v in vals.items()))


@pytest.mark.parametrize("name", list(FNS))
def test_shape_dtype_and_input_untouched(name):
    before = CLEAN.copy()
    out = FNS[name](CLEAN)
    assert out.dtype == np.uint8 and out.shape == CLEAN.shape
    assert np.array_equal(CLEAN, before)


@pytest.mark.parametrize("name", list(FNS))
def test_rejects_bad_input(name):
    with pytest.raises(ValueError):
        FNS[name](CLEAN.astype(np.float32))
    with pytest.raises(ValueError):
        FNS[name](CLEAN[..., 0])


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        me.median(CLEAN, ksize=4)
    with pytest.raises(ValueError):
        me.gamma(CLEAN, g=0)
    with pytest.raises(ValueError):
        me.clahe(CLEAN, tile=0)


# ---- Medyan ----
def _impulse_fraction(out, clean):
    """Temizden 100'den fazla sapan piksel oranı (kanal maksimumu)."""
    diff = np.abs(out.astype(int) - clean.astype(int)).max(axis=2)
    return (diff > 100).mean()


def test_median_reduces_salt_pepper():
    bad = d.degrade(CLEAN, "salt_pepper", 2)
    out = me.median(bad)
    f0, f1 = _impulse_fraction(bad, CLEAN), _impulse_fraction(out, CLEAN)
    p0, p1 = m.psnr(CLEAN, bad), m.psnr(CLEAN, out)
    pg = m.psnr(CLEAN, me.gaussian(bad))
    show("medyan/tuz-biber L2", impuls_once=f0, impuls_sonra=f1, psnr_once=p0, psnr_sonra=p1, psnr_gauss=pg)
    assert f1 < f0
    assert p1 - p0 >= 8.0  # kazanç ≥ 8 dB
    assert p1 - pg >= 3.0  # Gauss'a göre ≥ 3 dB fazla


# ---- Gauss / Bilateral ----
def test_gaussian_improves_noise_psnr():
    bad = d.degrade(CLEAN, "gaussian_noise", 2)
    p0, p1 = m.psnr(CLEAN, bad), m.psnr(CLEAN, me.gaussian(bad))
    show("gauss/gürültü L2", psnr_once=p0, psnr_sonra=p1)
    assert p1 > p0


def test_bilateral_improves_noise_psnr():
    bad = d.degrade(CLEAN, "gaussian_noise", 2)
    p0, p1 = m.psnr(CLEAN, bad), m.psnr(CLEAN, me.bilateral(bad))
    show("bilateral/gürültü L2", psnr_once=p0, psnr_sonra=p1)
    assert p1 > p0


def test_bilateral_preserves_edges_better_than_gaussian():
    clean = np.full((64, 64, 3), 80, dtype=np.uint8)
    clean[:, 32:] = 180  # keskin dikey kenar; σ=20'de kırpılma yok
    bad = d.gaussian_noise(clean, 20)
    ss_b = m.ssim(clean, me.bilateral(bad))
    ss_g = m.ssim(clean, me.gaussian(bad, sigma=1.5))

    def step(img):  # kenar komşuluğundaki adım yüksekliği
        g = img.astype(float).mean(axis=2)
        return g[:, 33:36].mean() - g[:, 28:31].mean()

    show("kenar", ssim_bilateral=ss_b, ssim_gauss=ss_g, adim_bilateral=step(me.bilateral(bad)),
         adim_gauss=step(me.gaussian(bad, sigma=1.5)), adim_temiz=step(clean))
    assert step(me.bilateral(bad)) > step(me.gaussian(bad, sigma=1.5))


# ---- Gamma ----
def test_gamma_identity_and_direction():
    assert np.array_equal(me.gamma(CLEAN, g=1.0), CLEAN)
    mu = CLEAN.mean()
    mu_b, mu_d = me.gamma(CLEAN, g=0.5).mean(), me.gamma(CLEAN, g=2.0).mean()
    show("gamma ortalama parlaklık", orijinal=mu, g05=mu_b, g2=mu_d)
    assert mu_b > mu > mu_d
    assert mu_b - mu >= 20  # g=0,5 için ortalama parlaklık ≥ 20 artmalı


def test_gamma_known_value():
    px = np.full((4, 4, 3), 64, dtype=np.uint8)
    out = me.gamma(px, g=0.5)[0, 0, 0]  # 255*sqrt(64/255) = 127.75 -> 128
    assert out == 128


# ---- Unsharp ----
def test_unsharp_increases_sharpness_of_blurred():
    bad = d.degrade(CLEAN, "gaussian_blur", 2)
    s0, s1 = m.sharpness(bad), m.sharpness(me.unsharp(bad))
    p0, p1 = m.psnr(CLEAN, bad), m.psnr(CLEAN, me.unsharp(bad))
    show("unsharp/bulanık L2", keskinlik_once=s0, keskinlik_sonra=s1, psnr_once=p0, psnr_sonra=p1)
    assert s1 >= 1.5 * s0  # keskinlik ≥ 1,5 kat


def test_unsharp_flat_unchanged():
    flat = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert np.array_equal(me.unsharp(flat), flat)


# ---- CLAHE ----
def test_clahe_increases_contrast_keeps_color():
    low = (CLEAN.astype(float) * 0.4 + 80).astype(np.uint8)  # düşük kontrast
    out = me.clahe(low)
    c0, c1 = m.contrast(low), m.contrast(out)
    lab0, lab1 = cv2.cvtColor(low, cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    ab_shift = np.abs(lab1[..., 1:].astype(int) - lab0[..., 1:].astype(int)).mean()
    l_shift = np.abs(lab1[..., 0].astype(int) - lab0[..., 0].astype(int)).mean()
    show("clahe", kontrast_once=c0, kontrast_sonra=c1, ab_ort_sapma=ab_shift, L_ort_sapma=l_shift)
    assert c1 >= 1.3 * c0  # kontrast ≥ 1,3 kat
    assert ab_shift < 0.05 * l_shift  # a/b sapması L sapmasının %5'inden az
