import cv2
import numpy as np

from src import download_data as dl


def _png(shape):
    img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_accepts_landscape_and_portrait_kodak_sizes():
    assert dl.is_valid_kodak(_png((512, 768, 3)))
    assert dl.is_valid_kodak(_png((768, 512, 3)))


def test_rejects_wrong_size_garbage_and_empty():
    assert not dl.is_valid_kodak(_png((100, 100, 3)))
    assert not dl.is_valid_kodak(b"")
    assert not dl.is_valid_kodak(b"<html>301 Moved</html>")  # yönlendirme gövdesi
    assert not dl.is_valid_kodak(_png((512, 768, 3))[:200])  # kesik dosya


def test_existing_valid_files_are_skipped_without_network(tmp_path, monkeypatch):
    good = _png((512, 768, 3))
    for n in range(1, dl.COUNT + 1):
        (tmp_path / f"kodim{n:02d}.png").write_bytes(good)

    def boom(*a, **k):
        raise AssertionError("ağ erişimi olmamalı")

    monkeypatch.setattr(dl.urllib.request, "urlopen", boom)
    assert dl.download(tmp_path) == (0, 24, [])


def test_corrupt_existing_file_is_redownloaded(tmp_path, monkeypatch):
    good = _png((768, 512, 3))
    (tmp_path / "kodim01.png").write_bytes(b"")  # 0 baytlık dosya (ilk indirme hatası gibi)
    for n in range(2, dl.COUNT + 1):
        (tmp_path / f"kodim{n:02d}.png").write_bytes(good)

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return good

    calls = []
    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda url, timeout: calls.append(url) or FakeResp())
    assert dl.download(tmp_path) == (1, 23, [])
    assert calls == [dl.URL.format(n=1)]
    assert dl.is_valid_kodak((tmp_path / "kodim01.png").read_bytes())
    assert not list(tmp_path.glob("*.part"))


def test_invalid_download_is_reported_and_not_saved(tmp_path, monkeypatch):
    class Bad:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda url, timeout: Bad())
    ok, skipped, failed = dl.download(tmp_path)
    assert (ok, skipped) == (0, 0) and failed == list(range(1, 25))
    assert not list(tmp_path.glob("kodim*"))
