"""Ölçüler.

Referanslı (psnr, ssim): yalnızca sentetik bozulma deneyinde.
Referanssız (sharpness, contrast, entropy): kullanıcı fotoğrafı için.
"""
import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _check(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Görüntü uint8 np.ndarray olmalı")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Görüntü (H, W, 3) RGB olmalı")


def _check_pair(ref, img):
    _check(ref)
    _check(img)
    if ref.shape != img.shape:
        raise ValueError("Görüntü boyutları aynı olmalı")


def _gray(img):
    _check(img)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def psnr(ref, img):
    """PSNR (dB), max=255. Özdeş görüntüler için +inf."""
    _check_pair(ref, img)
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(255.0**2 / mse))


def ssim(ref, img):
    """SSIM (kanal ekseni 2, data_range=255)."""
    _check_pair(ref, img)
    return float(structural_similarity(ref, img, channel_axis=2, data_range=255))


def sharpness(img):
    """Gri görüntünün Laplacian varyansı (yüksek = keskin)."""
    return float(cv2.Laplacian(_gray(img), cv2.CV_64F).var())


def contrast(img):
    """Gri düzeyin standart sapması (0-255 ölçeğinde)."""
    return float(_gray(img).astype(np.float64).std())


def entropy(img):
    """Gri histogramın Shannon entropisi (bit; 0-8)."""
    hist = np.bincount(_gray(img).ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())
