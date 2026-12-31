"""Kodak24 temiz görüntülerini data/clean/ altına indirir.

Çalıştırma:  python -m src.download_data [--dest KLASÖR]
Zaten geçerli olan dosyalar atlanır. Her indirme PNG olarak çözülebiliyorsa kaydedilir.
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

URL = "https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png"
COUNT = 24
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "clean"
EXPECTED_SHAPES = {(512, 768, 3), (768, 512, 3)}  # Kodak: yatay veya dikey


def is_valid_kodak(data: bytes) -> bool:
    """Baytlar çözülebilen, beklenen boyutta 3 kanallı bir PNG mi?"""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return img is not None and img.shape in EXPECTED_SHAPES


def download(dest=DEFAULT_DEST, timeout=60):
    """(başarılı, atlanan, başarısız) sayısını döndürür."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ok = skipped = 0
    failed = []
    for n in range(1, COUNT + 1):
        path = dest / f"kodim{n:02d}.png"
        if path.exists() and is_valid_kodak(path.read_bytes()):
            skipped += 1
            continue
        try:
            with urllib.request.urlopen(URL.format(n=n), timeout=timeout) as r:
                data = r.read()
            if not is_valid_kodak(data):
                raise ValueError("geçerli bir Kodak PNG'si değil")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            ok += 1
        except Exception as e:  # noqa: BLE001 - kullanıcıya göstermek için
            failed.append(n)
            print(f"kodim{n:02d}: HATA ({e})", file=sys.stderr)
    return ok, skipped, failed


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", default=DEFAULT_DEST)
    args = p.parse_args()
    ok, skipped, failed = download(args.dest)
    print(f"indirilen: {ok}, zaten var: {skipped}, başarısız: {len(failed)} -> {args.dest}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
