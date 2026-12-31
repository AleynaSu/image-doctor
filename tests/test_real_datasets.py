"""Gerçek bağımsız veri setleri: indirme mantığı (ağ olmadan) ve değerlendirme. Gerçek görüntü gerekmez; veri sentetik üretilir."""
import http.server
import io
import json
import threading
import zipfile
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import degradations as d
from src import diagnosis, methods
from src import download_real_datasets as drl
from src import metrics as m
from src import real_datasets as rd

ASTRONAUT = data.astronaut()
COFFEE = data.coffee()


def png(img):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def write_pair(folder, pid, deg, ref):
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{pid}_degraded.png"), cv2.cvtColor(deg, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(folder / f"{pid}_reference.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))


# ================= indirme: HTTP Range ile zip okuma =================
class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):
        body, rng = self.payload, self.headers.get("Range")
        if rng:
            a, b = (int(x) for x in rng.replace("bytes=", "").split("-"))
            b = min(b, len(body) - 1)
            chunk = body[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(body)}")
        else:
            chunk = body
            self.send_response(200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *a):
        pass


@pytest.fixture
def range_server():
    servers = []

    def start(payload):
        handler = type("H", (_RangeHandler,), {"payload": payload})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/x.zip"

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_remote_zip_reads_only_needed_members_via_range_requests(range_server):
    rng = np.random.default_rng(0)
    blobs = {f"d/{k}.bin": rng.bytes(1_500_000) for k in "abcd"}  # sıkıştırılamaz, 6 MB
    blobs["d/small.txt"] = b"merhaba"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, b in blobs.items():
            z.writestr(n, b)
    url = range_server(buf.getvalue())

    z, raw = drl.open_remote_zip(url)
    assert raw.size == len(buf.getvalue()) and sorted(z.namelist()) == sorted(blobs)
    assert z.read("d/small.txt") == b"merhaba"
    assert z.read("d/c.bin") == blobs["d/c.bin"]  # çok parçalı okuma, bayt bayt aynı
    assert raw.bytes_read < 0.75 * raw.size  # tüm zip indirilmedi (4 büyük üyeden yalnızca biri okundu)


# ================= indirme: seçim ve çift eşleştirme mantığı =================
def test_evenly_spaced_is_deterministic_and_sorted():
    assert drl.evenly_spaced(["e", "b", "a", "d", "c", "f"], 3) == ["a", "c", "f"]  # indeksler 0, round(2.5)=2, 5
    assert drl.evenly_spaced(list("abc"), 5) == ["a", "b", "c"]  # öğeden fazla istenirse tekrar yok
    assert drl.evenly_spaced(list("abcdefghij"), 4) == ["a", "d", "g", "j"]


def test_write_pair_rejects_undecodable_and_shape_mismatch(tmp_path):
    good, other = png(ASTRONAUT), png(COFFEE)
    with pytest.raises(ValueError, match="çözülemedi"):
        drl._write_pair(tmp_path, "x", b"bu bir resim degil", good)
    with pytest.raises(ValueError, match="boyutları farklı"):
        drl._write_pair(tmp_path, "x", good, other)
    assert not list(tmp_path.glob("*.png"))  # hatalıysa hiçbir dosya yazılmaz
    drl._write_pair(tmp_path, "ok", good, good)
    assert (tmp_path / "ok_degraded.png").exists() and (tmp_path / "ok_reference.png").exists()


def _fake_zip(monkeypatch, members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
    monkeypatch.setattr(drl, "open_remote_zip", lambda url: (zipfile.ZipFile(io.BytesIO(buf.getvalue())), SimpleNamespace(bytes_read=0)))


def test_fetch_lol_uses_eval15_and_keeps_low_as_degraded_high_as_reference(tmp_path, monkeypatch):
    low = {k: png(np.full((40, 60, 3), 10 + k, np.uint8)) for k in (1, 2, 3)}
    high = {k: png(np.full((40, 60, 3), 200 + k, np.uint8)) for k in (1, 2, 3)}
    members = {f"lol_dataset/eval15/low/{k}.png": low[k] for k in low} | {f"lol_dataset/eval15/high/{k}.png": high[k] for k in high}
    members["lol_dataset/our485/low/9.png"] = png(np.zeros((40, 60, 3), np.uint8))  # eğitim kümesi: kullanılmamalı
    members["lol_dataset/our485/high/9.png"] = png(np.zeros((40, 60, 3), np.uint8))
    _fake_zip(monkeypatch, members)
    n, _ = drl.fetch_lol(tmp_path, n=2)
    folder = tmp_path / "lol"
    assert n == 2 and sorted(p.name for p in folder.glob("*_degraded.png")) == ["1_degraded.png", "2_degraded.png"]
    for k in (1, 2):  # düşük ışık = bozuk, normal ışık = referans (ters olmamalı)
        assert (folder / f"{k}_degraded.png").read_bytes() == low[k] and (folder / f"{k}_reference.png").read_bytes() == high[k]
    man = pd.read_csv(folder / "manifest.csv")
    assert set(man.expected_kind) == {"low_contrast"} and not man.source_degraded.str.contains("our485").any()


def test_fetch_blur_picks_test_pairs_evenly_and_ignores_gamma_folder(tmp_path, monkeypatch):
    members, blur, sharp = {}, {}, {}
    for seq in ("GOPR_A", "GOPR_B"):
        for f in (1, 2, 3):
            b, s = np.full((30, 50, 3), f, np.uint8), np.full((30, 50, 3), 100 + f, np.uint8)
            blur[(seq, f)], sharp[(seq, f)] = png(b), png(s)
            members[f"test/{seq}/blur/{f:06d}.png"] = blur[(seq, f)]
            members[f"test/{seq}/sharp/{f:06d}.png"] = sharp[(seq, f)]
            members[f"test/{seq}/blur_gamma/{f:06d}.png"] = png(np.zeros((30, 50, 3), np.uint8))  # kullanılmamalı
    members["train/GOPR_T/blur/000001.png"] = png(np.zeros((30, 50, 3), np.uint8))  # eğitim bölümü: kullanılmamalı
    members["train/GOPR_T/sharp/000001.png"] = png(np.zeros((30, 50, 3), np.uint8))
    members["test/GOPR_A/blur/000009.png"] = png(np.zeros((30, 50, 3), np.uint8))  # eşi (sharp) yok: atlanmalı
    _fake_zip(monkeypatch, members)
    n, _ = drl.fetch_blur(tmp_path, n=3)
    folder = tmp_path / "blur"
    assert n == 3
    # sıralı çiftler: A1, A2, A3, B1, B2, B3 -> eşit aralık indeksleri 0, 2, 5
    assert sorted(p.name.replace("_degraded.png", "") for p in folder.glob("*_degraded.png")) == ["GOPR_A_000001", "GOPR_A_000003", "GOPR_B_000003"]
    assert (folder / "GOPR_B_000003_degraded.png").read_bytes() == blur[("GOPR_B", 3)]
    assert (folder / "GOPR_B_000003_reference.png").read_bytes() == sharp[("GOPR_B", 3)]
    assert set(pd.read_csv(folder / "manifest.csv").expected_kind) == {"gaussian_blur"}


def test_fetch_noise_picks_even_scenes_and_lowest_index_pair(tmp_path, monkeypatch):
    scenes = [f"{i:04d}_001_GP_00100_00100_4400_N" for i in (1, 2, 3, 4)]
    tree, noisy, gt = [], {}, {}
    for s in scenes:
        inst = s[:4]
        for idx in ("145", "034"):  # küçük indeks sonra listelenmiş: seçim sıralamaya göre olmalı
            for kind, store in (("GT", gt), ("NOISY", noisy)):
                path = f"SRGB/train/Data/{s}/{inst}_{kind}_SRGB_{idx}.PNG"
                tree.append({"type": "file", "path": path})
                store[path] = png(np.full((20, 30, 3), (10 if kind == "NOISY" else 200) + int(idx[-1]), np.uint8))

    def fake_get(url, timeout=120):
        if "/api/datasets/" in url:
            return json.dumps(tree).encode()
        from urllib.parse import unquote

        path = unquote(url.split("/resolve/main/")[1])
        return (noisy if "NOISY" in path else gt)[path]

    monkeypatch.setattr(drl, "_http_get", fake_get)
    n, _ = drl.fetch_noise(tmp_path, n=2)
    folder = tmp_path / "noise"
    assert n == 2 and sorted(p.name.replace("_degraded.png", "") for p in folder.glob("*_degraded.png")) == ["0001_034", "0004_034"]
    p_noisy = f"SRGB/train/Data/{scenes[0]}/0001_NOISY_SRGB_034.PNG"
    p_gt = f"SRGB/train/Data/{scenes[0]}/0001_GT_SRGB_034.PNG"
    assert (folder / "0001_034_degraded.png").read_bytes() == noisy[p_noisy]  # gürültülü = bozuk
    assert (folder / "0001_034_reference.png").read_bytes() == gt[p_gt]  # GT = referans


def test_fetch_is_idempotent_and_skips_existing_pairs(tmp_path, monkeypatch):
    members = {"lol_dataset/eval15/low/1.png": png(ASTRONAUT[:64, :64]), "lol_dataset/eval15/high/1.png": png(ASTRONAUT[:64, :64])}
    _fake_zip(monkeypatch, members)
    drl.fetch_lol(tmp_path, n=1)
    calls = []
    monkeypatch.setattr(drl, "_write_pair", lambda *a, **k: calls.append(a))
    drl.fetch_lol(tmp_path, n=1)
    assert calls == []  # çift zaten var: yeniden yazılmadı


# ================= değerlendirme =================
def test_find_pairs_lists_ids_sorted_and_includes_unpaired(tmp_path):
    write_pair(tmp_path, "b", ASTRONAUT[:32, :32], ASTRONAUT[:32, :32])
    write_pair(tmp_path, "a", ASTRONAUT[:32, :32], ASTRONAUT[:32, :32])
    (tmp_path / "c_degraded.png").write_bytes(png(ASTRONAUT[:32, :32]))  # eşi yok
    got = rd.find_pairs(tmp_path)
    assert [g[0] for g in got] == ["a", "b", "c"]
    assert got[2][2].name == "c_reference.png" and not got[2][2].exists()


def test_prepare_resize_same_factor_no_upscale_and_crop():
    big = np.random.default_rng(0).integers(0, 256, (1000, 1500, 3), dtype=np.uint8)
    deg, ref = rd.prepare(big, big.copy(), "resize")
    assert deg.shape == ref.shape == (512, 768, 3)  # uzun kenar 768, oran korunur, iki görüntü aynı hedef boyut
    small = ASTRONAUT[:300, :400]
    s_deg, s_ref = rd.prepare(small, small, "resize")
    assert s_deg.shape == small.shape  # küçük görüntü büyütülmez
    c_deg, c_ref = rd.prepare(big, big, "crop")
    assert c_deg.shape == (768, 768, 3) and np.array_equal(c_deg, big[116:884, 366:1134])  # orta kırpım, ölçeksiz
    assert rd.prepare(small, small, "crop")[0].shape == small.shape
    with pytest.raises(ValueError, match="boyutları farklı"):
        rd.prepare(big, big[:500], "resize")
    with pytest.raises(ValueError, match="bilinmeyen mod"):
        rd.prepare(big, big, "bilinmeyen")


def test_evaluate_pair_matches_independent_computation():
    deg = d.degrade(ASTRONAUT, "salt_pepper", 2, seed=0)
    row, out = rd.evaluate_pair(deg, ASTRONAUT)
    assert (row["pred_kind"], row["pred_level"], row["config"]) == ("salt_pepper", 2, "Medyan ksize=3")
    assert row["psnr_degraded"] == pytest.approx(m.psnr(ASTRONAUT, deg))
    assert row["psnr_recipe"] == pytest.approx(m.psnr(ASTRONAUT, methods.median(deg, ksize=3)))
    assert row["psnr_fixed_median3"] == pytest.approx(row["psnr_recipe"])  # tuz-biberde reçete = sabit medyan
    assert row["ssim_recipe"] == pytest.approx(m.ssim(ASTRONAUT, out))
    assert row["gain_recipe"] == pytest.approx(row["psnr_recipe"] - row["psnr_degraded"]) and row["gain_recipe"] > 8
    assert row["ref_pred_kind"] == diagnosis.diagnose(ASTRONAUT)[0]  # referans da teşhis edilir (ek bilgi)


def test_evaluate_pair_clean_diagnosis_leaves_image_untouched():
    row, out = rd.evaluate_pair(ASTRONAUT, ASTRONAUT)
    assert row["pred_kind"] == "clean" and row["config"] == "-" and np.array_equal(out, ASTRONAUT)
    assert np.isinf(row["psnr_degraded"]) and np.isnan(row["gain_recipe"])  # bozuk = referans: PSNR ∞, kazanç ∞ - ∞ = nan


def _synthetic_root(tmp_path):
    """lol/blur/noise: her birine iki küçük çift; blur'a ayrıca büyük bir çift (kırpım satırı üretmeli)."""
    root = tmp_path / "rd"
    for i, ref in enumerate((ASTRONAUT, COFFEE)):
        write_pair(root / "lol", f"p{i}", d.degrade(ref, "low_contrast", 3), ref)
        write_pair(root / "blur", f"p{i}", d.degrade(ref, "gaussian_blur", 2), ref)
        write_pair(root / "noise", f"p{i}", d.degrade(ref, "gaussian_noise", 2, seed=i), ref)
    big = cv2.resize(ASTRONAUT, (1500, 1000), interpolation=cv2.INTER_CUBIC)
    write_pair(root / "blur", "pbig", d.degrade(big, "gaussian_blur", 2), big)
    return root


def test_run_end_to_end_rows_sizes_pngs_and_independent_values(tmp_path):
    root = _synthetic_root(tmp_path)
    png_dir = tmp_path / "png"
    df = rd.run(root, png_dir=png_dir)
    assert (df["status"] == "ok").all()
    rs, cr = df[df["mode"] == "resize"], df[df["mode"] == "crop"]
    assert len(rs) == 7 and len(cr) == 1  # kırpım yalnızca uzun kenarı > 768 olan çiftte
    big = cr.iloc[0]
    assert (big.pair_id, big.orig_h, big.orig_w, big.h, big.w) == ("pbig", 1000, 1500, 768, 768)
    assert tuple(rs[rs.pair_id == "pbig"][["h", "w"]].iloc[0]) == (512, 768)
    # birincil protokolde sentetik bozulmalar beklenen türde teşhis edilmeli (astronaut)
    for ds, kind in rd.DATASETS.items():
        r = rs[(rs.dataset == ds) & (rs.pair_id == "p0")].iloc[0]
        assert r.expected_kind == kind and r.pred_kind == kind and bool(r.kind_correct), ds
    # bağımsız hesap: p0 / noise
    deg = d.degrade(ASTRONAUT, "gaussian_noise", 2, seed=0)
    r = rs[(rs.dataset == "noise") & (rs.pair_id == "p0")].iloc[0]
    assert r.psnr_degraded == pytest.approx(m.psnr(ASTRONAUT, deg), abs=1e-4)  # PNG kayıpsız yazıldı
    assert (r.pred_kind, r.pred_level) == diagnosis.diagnose(deg)
    # yalnızca birincil protokolde montaj PNG'si
    assert sorted(p.name for p in (png_dir / "blur").glob("*.png")) == ["p0.png", "p1.png", "pbig.png"]
    assert len(list(png_dir.rglob("*.png"))) == 7
    assert rd.run(root, png_dir=None).shape == df.shape  # png_dir=None: dosya yazılmaz, aynı satırlar


def test_run_records_errors_instead_of_hiding_them(tmp_path):
    root = tmp_path / "rd"
    write_pair(root / "lol", "ok", d.degrade(ASTRONAUT, "low_contrast", 3), ASTRONAUT)
    (root / "lol" / "eksik_degraded.png").write_bytes(png(ASTRONAUT))  # referansı yok
    write_pair(root / "lol", "boyut", ASTRONAUT, COFFEE)  # boyutlar farklı
    (root / "lol" / "bozuk_degraded.png").write_bytes(b"png degil")
    (root / "lol" / "bozuk_reference.png").write_bytes(png(ASTRONAUT))
    df = rd.run(root, datasets=["lol"], png_dir=None)
    st = df.set_index("pair_id")["status"]
    assert st["ok"] == "ok"
    assert st["eksik"].startswith("HATA") and "eksik_reference.png" in st["eksik"]
    assert st["boyut"].startswith("HATA") and "boyutları farklı" in st["boyut"]
    assert st["bozuk"].startswith("HATA") and "bozuk_degraded.png" in st["bozuk"]
    s = rd.summarize(df).set_index("dataset").loc["lol"]
    assert (s.n_pairs, s.n_ok, s.n_error) == (4, 1, 3)  # hatalı çiftler sayılır ama ortalamalara girmez


def test_wilson_interval_hand_computed():
    assert rd.wilson_interval(15, 15) == (pytest.approx(0.7961, abs=1e-3), 1.0)
    lo, hi = rd.wilson_interval(0, 15)
    assert lo == 0.0 and hi == pytest.approx(0.2041, abs=1e-3)
    lo, hi = rd.wilson_interval(1, 15)
    assert (lo, hi) == (pytest.approx(0.0118, abs=1e-3), pytest.approx(0.2982, abs=1e-3))
    lo, hi = rd.wilson_interval(1, 2)
    assert (lo, hi) == (pytest.approx(0.0945, abs=1e-3), pytest.approx(0.9055, abs=1e-3))
    assert all(np.isnan(rd.wilson_interval(0, 0)))


def test_summarize_hand_computed():
    base = dict(mode="resize", dataset="lol", ssim_degraded=0.1, ssim_recipe=0.2, ssim_fixed_median3=0.1)
    rows = [
        dict(base, status="ok", kind_correct=True, pred_kind="low_contrast", psnr_degraded=10.0, psnr_recipe=12.0,
             psnr_fixed_median3=9.0, gain_recipe=2.0, gain_fixed_median3=-1.0, config="CLAHE clip_limit=4", ref_pred_kind="clean"),
        dict(base, status="ok", kind_correct=False, pred_kind="clean", psnr_degraded=20.0, psnr_recipe=20.0,
             psnr_fixed_median3=18.0, gain_recipe=0.0, gain_fixed_median3=-2.0, config="-", ref_pred_kind="low_contrast"),
        dict(base, status="HATA: ValueError: x"),
    ]
    s = rd.summarize(pd.DataFrame(rows)).set_index("dataset")
    r = s.loc["lol"]
    assert (r.n_pairs, r.n_ok, r.n_error, r.type_accuracy) == (3, 2, 1, 0.5)
    assert r.type_accuracy_ci_low == pytest.approx(0.0945, abs=1e-3) and r.type_accuracy_ci_high == pytest.approx(0.9055, abs=1e-3)
    assert set(r.predicted.split()) == {"low_contrast:1", "clean:1"}
    assert (r.mean_psnr_degraded, r.mean_psnr_recipe, r.mean_psnr_fixed_median3) == (15.0, 16.0, 13.5)
    assert (r.mean_gain_recipe, r.mean_gain_fixed_median3) == (1.0, -1.5)
    assert (r.share_recipe_improved, r.share_recipe_worse, r.share_recipe_untouched) == (0.5, 0.0, 0.5)
    assert r.reference_diagnosed_clean == 0.5
    assert s.loc["ALL", "n_ok"] == 2 and s.loc["ALL", "mean_gain_recipe"] == 1.0


# ================= depoya girmiş sonuç dosyaları =================
def _committed():
    if not (rd.OUT_CSV.exists() and rd.SUMMARY_CSV.exists()):
        pytest.skip("results/real_datasets*.csv yok")
    return pd.read_csv(rd.OUT_CSV), pd.read_csv(rd.SUMMARY_CSV)


def test_committed_results_have_expected_structure():
    df, _ = _committed()
    rs = df[df["mode"] == "resize"]
    assert rs.groupby("dataset").size().to_dict() == {"blur": 15, "lol": 15, "noise": 15}
    assert (df["status"] == "ok").all()  # hata satırı yok (olsaydı burada görünürdü)
    assert set(df[df["mode"] == "crop"]["dataset"]) == {"blur", "noise"}  # LOL zaten <= 768 px
    assert (rs[["h", "w"]].max(axis=1) <= 768).all()
    assert df[df["mode"] == "crop"][["h", "w"]].max().max() <= 768
    expected = rs.dataset.map(rd.DATASETS)
    assert (rs.expected_kind == expected).all()


def test_committed_summary_matches_recomputation_from_rows():
    df, summary = _committed()
    again = rd.summarize(df)
    pd.testing.assert_frame_equal(again.reset_index(drop=True), summary, check_exact=False, atol=1e-4, rtol=1e-4)


def test_downloaded_data_and_png_outputs_are_not_tracked_by_git():
    import subprocess

    if not (rd.ROOT / ".gitignore").exists() or not (rd.ROOT / ".git").exists():
        pytest.skip(".gitignore ve git deposu teslim zip'inde yok; depoda denenir")
    gi = (rd.ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/real_datasets/" in gi and "results/real_datasets/" in gi
    tracked = subprocess.run(["git", "ls-files", "data/real_datasets", "results/real_datasets"], cwd=rd.ROOT,
                             capture_output=True, text=True).stdout.strip()
    assert tracked == ""  # ne indirilen görüntüler ne de onlardan türeyen montajlar depoda
