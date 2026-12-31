"""Bağımsız gerçek veri setlerinden 15'er eşleşmiş çift indirir (data/real_datasets/<lol|blur|noise>/).

Bu veriler yalnızca BAĞIMSIZ TEST içindir; eşik ve kuralları ayarlamak için kullanılmaz.
Kaynaklar (kaynak, lisans ve atıf ayrıntısı NOTLAR.md'de):
  lol   : LOL (Wei ve ark., BMVC 2018), Hugging Face geekyrakshit/LoL-Dataset, eval15 klasörü (15 test çifti)
  blur  : GoPro_Large (Nah ve ark., CVPR 2017), Hugging Face snah/GOPRO_Large, test bölümü, blur/sharp
  noise : SIDD-CC (Mohammadi ve ark.; SIDD'den türetilmiş: Abdelhamed ve ark., CVPR 2018), Hugging Face MhdMohammadi/SIDD-CC, sRGB train

Büyük zip'lerin yalnızca gerekli üyeleri HTTP Range istekleriyle okunur (tüm zip indirilmez).
Dosyalar `<id>_degraded.png` ve `<id>_reference.png` adıyla yazılır; her klasörde manifest.csv bulunur.
İndirilen dosyalar güvenilmeyen veridir: yalnızca OpenCV ile çözülür, hiçbir şey çalıştırılmaz.

Çalıştırma:  python -m src.download_real_datasets [lol] [blur] [noise]
"""
import csv
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "real_datasets"
N_PAIRS = 15
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
LOL_REPO, GOPRO_REPO, SIDD_REPO = "geekyrakshit/LoL-Dataset", "snah/GOPRO_Large", "MhdMohammadi/SIDD-CC"
LOL_ZIP, GOPRO_ZIP = "lol_dataset.zip", "GOPRO_Large.zip"


class HttpRangeFile(io.RawIOBase):
    """Uzak bir dosyayı HTTP Range istekleriyle okunabilir/aranabilir yapar (zipfile için)."""

    def __init__(self, url, timeout=60):
        self.timeout = timeout
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self.url = r.geturl()  # yönlendirme sonrası (CDN) adres
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if len(buf) == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        self.bytes_read += len(data)
        return len(data)


def open_remote_zip(url):
    raw = HttpRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20)), raw


def decodes_ok(data):
    """Baytlar çözülebilen 3 kanallı bir görüntü mü? (şekil, hata) döndürür."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else img.shape


def evenly_spaced(items, n):
    """Sıralı listeden n öğeyi eşit aralıkla seçer (deterministik)."""
    items = sorted(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def _write_pair(folder, pair_id, deg_bytes, ref_bytes):
    deg_shape, ref_shape = decodes_ok(deg_bytes), decodes_ok(ref_bytes)
    if deg_shape is None or ref_shape is None:
        raise ValueError(f"{pair_id}: görüntü çözülemedi")
    if deg_shape != ref_shape:
        raise ValueError(f"{pair_id}: çift boyutları farklı {deg_shape} / {ref_shape}")
    (folder / f"{pair_id}_degraded.png").write_bytes(deg_bytes)
    (folder / f"{pair_id}_reference.png").write_bytes(ref_bytes)
    return deg_shape


def _pair_done(folder, pair_id):
    d, r = folder / f"{pair_id}_degraded.png", folder / f"{pair_id}_reference.png"
    return d.exists() and r.exists() and d.stat().st_size > 0 and r.stat().st_size > 0


def _write_manifest(folder, rows):
    with open(folder / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fetch_lol(dest=DEST, n=N_PAIRS):
    folder = Path(dest) / "lol"
    folder.mkdir(parents=True, exist_ok=True)
    z, raw = open_remote_zip(HF.format(repo=LOL_REPO, path=LOL_ZIP))
    lows = sorted(x for x in z.namelist() if x.startswith("lol_dataset/eval15/low/") and x.endswith(".png"))
    rows = []
    for low in lows[:n]:
        high = low.replace("/low/", "/high/")
        pid = Path(low).stem
        if not _pair_done(folder, pid):
            _write_pair(folder, pid, z.read(low), z.read(high))
        rows.append(dict(dataset="lol", pair_id=pid, expected_kind="low_contrast", source_repo=LOL_REPO,
                         source_degraded=low, source_reference=high))
    _write_manifest(folder, rows)
    return len(rows), raw.bytes_read


def fetch_blur(dest=DEST, n=N_PAIRS):
    folder = Path(dest) / "blur"
    folder.mkdir(parents=True, exist_ok=True)
    z, raw = open_remote_zip(HF.format(repo=GOPRO_REPO, path=GOPRO_ZIP))
    names = set(z.namelist())
    blurs = [x for x in names if x.startswith("test/") and "/blur/" in x and x.endswith(".png")]
    pairs = [x for x in blurs if x.replace("/blur/", "/sharp/") in names]
    rows = []
    for b in evenly_spaced(pairs, n):
        s = b.replace("/blur/", "/sharp/")
        seq = b.split("/")[1]
        pid = f"{seq}_{Path(b).stem}"
        if not _pair_done(folder, pid):
            _write_pair(folder, pid, z.read(b), z.read(s))
        rows.append(dict(dataset="blur", pair_id=pid, expected_kind="gaussian_blur", source_repo=GOPRO_REPO,
                         source_degraded=b, source_reference=s))
    _write_manifest(folder, rows)
    return len(rows), raw.bytes_read


def _http_get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch_noise(dest=DEST, n=N_PAIRS):
    folder = Path(dest) / "noise"
    folder.mkdir(parents=True, exist_ok=True)
    tree = json.loads(_http_get(f"https://huggingface.co/api/datasets/{SIDD_REPO}/tree/main/SRGB/train/Data?recursive=true"))
    files = [t["path"] for t in tree if t["type"] == "file" and t["path"].upper().endswith(".PNG")]
    gt = {Path(p).name.replace("_GT_SRGB_", "|"): p for p in files if "_GT_SRGB_" in p}
    scenes = {}
    for key, gt_path in gt.items():  # key: "<id>|<idx>.PNG"
        noisy_path = gt_path.replace("_GT_SRGB_", "_NOISY_SRGB_")
        if noisy_path in files:
            scenes.setdefault(gt_path.split("/")[-2], []).append((key, gt_path, noisy_path))
    chosen = evenly_spaced(scenes, n)  # sahne klasörleri, eşit aralıkla
    rows, total = [], 0
    for scene in chosen:
        key, gt_path, noisy_path = sorted(scenes[scene])[0]  # sahnedeki en küçük indeksli çift
        inst, idx = key.split("|")
        pid = f"{inst}_{Path(idx).stem}"
        if not _pair_done(folder, pid):
            noisy = _http_get(HF.format(repo=SIDD_REPO, path=urllib.parse.quote(noisy_path)))
            ref = _http_get(HF.format(repo=SIDD_REPO, path=urllib.parse.quote(gt_path)))
            total += len(noisy) + len(ref)
            _write_pair(folder, pid, noisy, ref)
        rows.append(dict(dataset="noise", pair_id=pid, expected_kind="gaussian_noise", source_repo=SIDD_REPO,
                         source_degraded=noisy_path, source_reference=gt_path))
    _write_manifest(folder, rows)
    return len(rows), total


def fetch_noise_split(dest=DEST, n=30):
    """SIDD-CC'den 30 YENİ çift (ilk testte kullanılan 15 sahne hariç), sahneler dönüşümlü AYAR/TEST'e bölünür.
    data/real_datasets/noise_split/ altına iner; manifest.csv'de 'split' sütunu vardır."""
    folder = Path(dest) / "noise_split"
    folder.mkdir(parents=True, exist_ok=True)
    tree = json.loads(_http_get(f"https://huggingface.co/api/datasets/{SIDD_REPO}/tree/main/SRGB/train/Data?recursive=true"))
    files = {t["path"] for t in tree if t["type"] == "file" and t["path"].upper().endswith(".PNG")}
    scenes = {}
    for gt_path in sorted(files):
        if "_GT_SRGB_" in gt_path and gt_path.replace("_GT_SRGB_", "_NOISY_SRGB_") in files:
            scenes.setdefault(gt_path.split("/")[-2], []).append(gt_path)
    old = set()
    old_manifest = Path(dest) / "noise" / "manifest.csv"
    if old_manifest.exists():
        with open(old_manifest, encoding="utf-8") as f:
            old = {r["source_degraded"].split("/")[-2] for r in csv.DictReader(f)}
    fresh = {k: v for k, v in scenes.items() if k not in old}
    chosen = evenly_spaced(fresh, n)
    rows, total = [], 0
    for i, scene in enumerate(chosen):
        gt_path = sorted(fresh[scene])[0]
        noisy_path = gt_path.replace("_GT_SRGB_", "_NOISY_SRGB_")
        inst, idx = Path(gt_path).name.split("_GT_SRGB_")
        pid = f"{inst}_{Path(idx).stem}"
        if not _pair_done(folder, pid):
            noisy = _http_get(HF.format(repo=SIDD_REPO, path=urllib.parse.quote(noisy_path)))
            ref = _http_get(HF.format(repo=SIDD_REPO, path=urllib.parse.quote(gt_path)))
            total += len(noisy) + len(ref)
            _write_pair(folder, pid, noisy, ref)
        rows.append(dict(dataset="noise_split", pair_id=pid, expected_kind="gaussian_noise", source_repo=SIDD_REPO,
                         source_degraded=noisy_path, source_reference=gt_path, split="tune" if i % 2 == 0 else "test"))
    _write_manifest(folder, rows)
    return len(rows), total


FETCHERS = {"lol": fetch_lol, "blur": fetch_blur, "noise": fetch_noise, "noise_split": fetch_noise_split}


def main(argv=None):
    wanted = list(argv if argv is not None else sys.argv[1:]) or [n for n in FETCHERS if n != "noise_split"]  # noise_split yalnızca isteyince (1,1 GB)
    for name in wanted:
        if name not in FETCHERS:
            sys.exit(f"Bilinmeyen veri seti: {name} (seçenekler: {', '.join(FETCHERS)})")
    for name in wanted:
        try:
            n, nbytes = FETCHERS[name]()
            print(f"{name}: {n} çift hazır (bu çalıştırmada {nbytes / 1e6:.1f} MB indirildi) -> {DEST / name}")
        except Exception as e:  # noqa: BLE001 - kullanıcıya göstermek için
            print(f"{name}: HATA ({type(e).__name__}: {e})", file=sys.stderr)


if __name__ == "__main__":
    main()
