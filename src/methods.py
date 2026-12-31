"""İyileştirme yöntemleri: f(img, **params) -> RGB uint8 (girdi değiştirilmez)."""
import cv2
import numpy as np


def _check(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Görüntü uint8 np.ndarray olmalı")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Görüntü (H, W, 3) RGB olmalı")


def gaussian(img, sigma=1.0):
    """Gauss yumuşatma (gürültü azaltma)."""
    _check(img)
    if sigma <= 0:
        raise ValueError("sigma > 0 olmalı")
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def median(img, ksize=3):
    """Medyan filtre (tuz-biber için)."""
    _check(img)
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize 3 veya daha büyük bir tek sayı olmalı")
    return cv2.medianBlur(img, int(ksize))


def bilateral(img, d=7, sigma_color=50, sigma_space=50):
    """Bilateral filtre (kenar koruyarak gürültü azaltma)."""
    _check(img)
    if d < 1 or sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("d >= 1, sigma_color > 0, sigma_space > 0 olmalı")
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def clahe(img, clip_limit=2.0, tile=8):
    """CLAHE: Lab (OpenCV 8-bit) uzayının yalnızca L kanalına uygulanır."""
    _check(img)
    if clip_limit <= 0 or tile < 1:
        raise ValueError("clip_limit > 0 ve tile >= 1 olmalı")
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    lab[..., 0] = op.apply(np.ascontiguousarray(lab[..., 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gamma(img, g=0.7):
    """Gamma düzeltme: out = 255*(in/255)^g. g<1 aydınlatır, g>1 karartır."""
    _check(img)
    if g <= 0:
        raise ValueError("g > 0 olmalı")
    lut = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** g), 0, 255).astype(np.uint8)
    return lut[img]


def unsharp(img, sigma=1.5, amount=1.0):
    """Unsharp mask: img + amount*(img - gaussian(img))."""
    _check(img)
    if sigma <= 0 or amount < 0:
        raise ValueError("sigma > 0 ve amount >= 0 olmalı")
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=sigma)
    return np.clip(np.rint(f + amount * (f - blur)), 0, 255).astype(np.uint8)


# Arayüz ve ileride reçete için tek kaynak: her yöntemin ana parametresi ve kaydırıcı aralığı
METHODS = {
    "Gauss": {"fn": gaussian, "param": "sigma", "min": 0.5, "max": 3.0, "default": 1.0, "step": 0.1},
    "Medyan": {"fn": median, "param": "ksize", "min": 3, "max": 9, "default": 3, "step": 2},
    "Bilateral": {"fn": bilateral, "param": "sigma_color", "min": 10.0, "max": 150.0, "default": 50.0, "step": 5.0},
    "CLAHE": {"fn": clahe, "param": "clip_limit", "min": 1.0, "max": 8.0, "default": 2.0, "step": 0.5},
    "Gamma": {"fn": gamma, "param": "g", "min": 0.3, "max": 3.0, "default": 0.7, "step": 0.1},
    "Unsharp mask": {"fn": unsharp, "param": "amount", "min": 0.2, "max": 3.0, "default": 1.0, "step": 0.1},
}
