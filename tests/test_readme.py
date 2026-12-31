"""README'deki sonuç tablosu ve komutlar depodaki gerçekle tutarlı kalsın."""
import re

import pandas as pd
import pytest

from src import experiments as ex

ROOT = ex.ROOT  # README/NOTLAR yolları
README = (ROOT / "README.md").read_text(encoding="utf-8")
ROWS = {"Gauss gürültüsü": "gaussian_noise", "Tuz-biber": "salt_pepper", "Gauss bulanıklığı": "gaussian_blur",
        "Düşük kontrast": "low_contrast", "Tümü": "ALL_DEGRADED"}
COLS = ["none", "fixed_median3", "recipe", "oracle"]


def _row(label):
    m = re.search(rf"^\|\s*(?:\*\*)?{re.escape(label)}(?:\*\*)?\s*\|(.*)\|\s*$", README, re.M)
    assert m, f"README'de '{label}' satırı yok"
    return [float(c.strip().strip("*").replace(",", ".")) for c in m.group(1).split("|")]


def test_result_table_matches_compare_csv():
    path = ROOT / "results" / "compare.csv"
    if not path.exists():
        pytest.skip("results/compare.csv yok")
    comp = pd.read_csv(path)
    comp = comp[comp.level.astype(str) == "all"]
    for label, kind in ROWS.items():
        sel = comp[comp.degradation == kind].set_index("strategy").psnr
        assert _row(label) == [round(float(sel[c]), 2) for c in COLS], label


def test_commands_refer_to_existing_runnable_modules():
    mods = set(re.findall(r"python -m src\.(\w+)", README))
    assert {"download_data", "experiments", "diagnosis", "recipe", "compare", "crossval"} <= mods
    for m in mods:
        src = (ROOT / "src" / f"{m}.py").read_text(encoding="utf-8")
        assert 'if __name__ == "__main__"' in src, m


def test_readme_lists_steps_in_pipeline_order():
    steps = ("download_data", "experiments", "diagnosis", "recipe", "compare", "crossval")
    order = [README.index(f"python -m src.{m}") for m in steps]
    assert order == sorted(order)


# ---- çapraz doğrulama tabloları (README ve NOTLAR.md), results/crossval.csv ile tutarlı olmalı ----
NOTLAR = (ROOT / "NOTLAR.md").read_text(encoding="utf-8")
CV_CSV = ROOT / "results" / "crossval.csv"
# satır etiketi -> (metrik, grup, biçim)
CV_ROWS = {
    "Tür doğruluğu": ("type_accuracy", "all", "pct"),
    "Tür ve şiddet doğruluğu": ("type_level_accuracy", "all", "pct"),
    "Şiddet doğruluğu (tür doğruyken)": ("level_accuracy_given_type", "all", "pct"),
    "Temiz görüntüyü temiz bulma": ("type_recall", "clean", "pct"),
    "Düşük kontrastı bulma": ("type_recall", "low_contrast", "pct"),
    "PSNR: hiçbir şey": ("psnr_none", "all", "db"),
    "PSNR: sabit (medyan k=3)": ("psnr_fixed_median3", "all", "db"),
    "PSNR: reçete": ("psnr_recipe", "all", "db"),
    "PSNR: oracle": ("psnr_oracle", "all", "db"),
    "Reçete − sabit (dB)": ("gain_recipe_vs_fixed", "all", "db"),
    "Reçete − hiçbir şey (dB)": ("gain_recipe_vs_none", "all", "db"),
    "Oracle − reçete (dB)": ("gap_oracle_vs_recipe", "all", "db"),
}


def _cv_cells(doc, label):
    m = re.search(rf"^\|\s*{re.escape(label)}\s*\|(.*)\|\s*$", doc, re.M)
    assert m, f"'{label}' satırı yok"
    return [float(c.strip().replace("%", "").replace("+", "").replace("−", "-").replace(",", ".")) for c in m.group(1).split("|")]


def _cv_expected(csv, label, scheme):
    metric, group, fmt = CV_ROWS[label]
    v = csv[(csv.scheme == scheme) & (csv.metric == metric) & (csv.group == group)].value.iloc[0]
    return round(v * 100, 1) if fmt == "pct" else round(v, 2)


def test_crossval_tables_match_crossval_csv():
    if not CV_CSV.exists():
        pytest.skip("results/crossval.csv yok")
    csv = pd.read_csv(CV_CSV)
    # NOTLAR.md: 12 satır x (aynı görüntüler, çapraz doğrulama, A->B, B->A)
    for label in CV_ROWS:
        got = _cv_cells(NOTLAR, label)
        assert got == [_cv_expected(csv, label, s) for s in ("in_sample", "crossval", "A_to_B", "B_to_A")], label
    # README.md: seçilmiş altı satır x (aynı görüntüler, çapraz doğrulama)
    for label in ("Tür doğruluğu", "Tür ve şiddet doğruluğu", "PSNR: sabit (medyan k=3)", "PSNR: reçete", "PSNR: oracle", "Reçete − sabit (dB)"):
        assert _cv_cells(README, label) == [_cv_expected(csv, label, s) for s in ("in_sample", "crossval")], label


# ---- bağımsız gerçek veri testi: NOTLAR.md tabloları ve README satırı, results/real_datasets_summary.csv ile tutarlı olmalı ----
RD_SUMMARY = ROOT / "results" / "real_datasets_summary.csv"
RD_LABELS = {  # NOTLAR.md satır etiketi -> (mod, veri seti)
    "LOL: düşük ışık": ("resize", "lol"), "GoPro: hareket bulanıklığı": ("resize", "blur"),
    "SIDD-CC: gerçek gürültü": ("resize", "noise"), "Hepsi (birincil protokol)": ("resize", "ALL"),
    "GoPro: hareket bulanıklığı (kırpım)": ("crop", "blur"), "SIDD-CC: gerçek gürültü (kırpım)": ("crop", "noise"),
    "Hepsi (kırpım, yalnızca büyük görüntüler)": ("crop", "ALL"),
}


def _num(cell):
    return float(re.sub(r"[%+]", "", cell.strip()).replace("−", "-").replace(",", "."))


def _rd_row(label):
    m = re.search(rf"^\|\s*{re.escape(label)}\s*\|(.*)\|\s*$", NOTLAR, re.M)
    assert m, f"NOTLAR.md'de '{label}' satırı yok"
    return [c.strip() for c in m.group(1).split("|")]


def test_real_dataset_tables_in_notlar_match_summary_csv():
    if not RD_SUMMARY.exists():
        pytest.skip("results/real_datasets_summary.csv yok")
    s = pd.read_csv(RD_SUMMARY).set_index(["mode", "dataset"])
    for label, key in RD_LABELS.items():
        r, c = s.loc[key], _rd_row(label)
        assert int(c[0]) == r.n_ok, label
        assert _num(c[2]) == round(r.type_accuracy * 100, 1), label
        lo, hi = (_num(x) for x in c[3].split("–"))
        assert (lo, hi) == (round(r.type_accuracy_ci_low * 100, 1), round(r.type_accuracy_ci_high * 100, 1)), label
        assert [_num(x) for x in c[5:8]] == [round(r.mean_psnr_degraded, 2), round(r.mean_psnr_recipe, 2), round(r.mean_psnr_fixed_median3, 2)], label
        assert [_num(x) for x in c[8:10]] == [round(r.mean_gain_recipe, 2), round(r.mean_gain_fixed_median3, 2)], label
        assert [_num(x) for x in c[10:12]] == [round(r.share_recipe_improved * 100, 1), round(r.share_recipe_worse * 100, 1)], label


def test_readme_real_dataset_line_matches_summary_csv_and_documents_commands():
    if not RD_SUMMARY.exists():
        pytest.skip("results/real_datasets_summary.csv yok")
    s = pd.read_csv(RD_SUMMARY).set_index(["mode", "dataset"])
    tr = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    acc = lambda ds: f"%{tr(s.loc[('resize', ds)].type_accuracy * 100, 1)}"
    line = next(l for l in README.splitlines() if "download_real_datasets" in l)
    assert line.count("download_real_datasets") == 1 and "python -m src.real_datasets" in line
    assert f"tür doğruluğu {acc('ALL')} (LOL {acc('lol')}, GoPro {acc('blur')}, SIDD-CC {acc('noise')})" in line
    assert f"−{tr(abs(s.loc[('resize', 'ALL')].mean_gain_recipe), 2)} dB" in line and s.loc[("resize", "ALL")].mean_gain_recipe < 0
    assert "NOTLAR.md" in line and "git'te yok" in line


def test_readme_short_answer_real_data_warning_matches_summary_and_features():
    """README "Kısa cevap" paragrafındaki gerçek veri uyarısının sayıları CSV'lerle ve yayındaki eşikle tutarlı olmalı."""
    rd_csv = ROOT / "results" / "real_datasets.csv"
    if not (RD_SUMMARY.exists() and rd_csv.exists()):
        pytest.skip("gerçek veri sonuçları yok")
    from src import diagnosis

    s = pd.read_csv(RD_SUMMARY).set_index(["mode", "dataset"])
    rows = pd.read_csv(rd_csv)
    para = next(p for p in README.split("\n\n") if p.startswith("**Gerçek veride sonuç karışık**"))
    tr = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    sg = lambda x: ("+" if x >= 0 else "−") + tr(abs(x), 2)
    lol, blur, noise = (s.loc[("resize", k)] for k in ("lol", "blur", "noise"))
    for r in (lol, blur, noise):
        assert r.n_ok == 15 and f"n={int(r.n_ok)}" in para  # "n=15" ifadesi gerçek çift sayısı
    assert f"tür {int(round(lol.type_accuracy * 15))}/15 doğru" in para and f"reçete {int(round(lol.share_recipe_improved * 15))}/15 çiftte" in para
    assert f"({sg(lol.mean_gain_recipe)} dB)" in para
    assert f"({sg(blur.mean_gain_recipe)} dB, tür doğruluğu %{tr(blur.type_accuracy * 100, 1)})" in para and abs(blur.mean_gain_recipe) < 0.5  # "nötr"
    assert f"(%{tr(noise.type_accuracy * 100, 1)})" in para and f"{sg(noise.mean_gain_recipe)} dB" in para
    sigma = rows[(rows["dataset"] == "noise") & (rows["mode"] == "crop")]["noise_sigma"].median()  # gürültünün korunduğu (kırpım) ölçüm
    assert f"σ̂ medyanı {tr(sigma, 1)}" in para and f"eşik {tr(diagnosis.THRESHOLDS['noise_sigma'][0], 2)}" in para
    for needle in ("uzamsal ilişkili", "Immerkær", "n=15", "resmî SIDD", "karşılaştırılamaz", "ayarlanmadı"):
        assert needle in para, needle


def test_notlar_names_every_source_license_and_citation():
    for needle in ("geekyrakshit/LoL-Dataset", "snah/GOPRO_Large", "MhdMohammadi/SIDD-CC", "Wei, Wang, Yang, Liu", "Nah, Kim, Lee",
                   "Abdelhamed, Lin, Brown", "CC BY 4.0", "MIT License", "unknown", "Lisans belirtilmemiş"):
        assert needle in NOTLAR, needle


def test_repeated_split_numbers_quoted_in_docs_match_crossval_csv():
    if not CV_CSV.exists():
        pytest.skip("results/crossval.csv yok")
    csv = pd.read_csv(CV_CSV)
    rep = csv[csv.scheme == "repeat"].set_index("metric").value
    tr = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    assert rep["recipe_beats_fixed_share"] == 1.0 and "100 bölmenin 100'ünde" in NOTLAR
    gain = f"+{tr(rep['gain_recipe_vs_fixed_mean'], 2)}"
    acc = f"%{tr(rep['type_level_accuracy_mean'] * 100, 1)}"
    lo, hi = tr(rep["type_level_accuracy_min"] * 100, 1), tr(rep["type_level_accuracy_max"] * 100, 1)
    for doc in (README, NOTLAR):
        assert gain in doc and acc in doc and f"%{lo}–%{hi}" in doc
    assert f"std {tr(rep['gain_recipe_vs_fixed_sd'], 2)}" in README


def test_readme_links_and_entry_points_exist():
    for rel in re.findall(r"\]\(([^)#]+)\)", README):
        assert (ROOT / rel).exists(), rel
    assert "streamlit run app/app.py" in README and "pytest" in README and "requirements.txt" in README


def test_noise_split_numbers_in_docs_match_summary_csv():
    """README ve NOTLAR'daki SIDD-CC AYAR/TEST sayıları results/real_noise_split_summary.csv ile tutarlı olmalı."""
    path = ROOT / "results" / "real_noise_split_summary.csv"
    if not path.exists():
        pytest.skip("results/real_noise_split_summary.csv yok")
    s = pd.read_csv(path).set_index(["split", "cfg", "mode"])
    tr = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    sg = lambda x: ("+" if x >= 0 else "−") + tr(abs(x), 2)
    old, new = s.loc[("test", "eski", "resize")], s.loc[("test", "yeni", "resize")]
    for text in (README, NOTLAR):
        short = lambda x: tr(x, 1).removesuffix(",0")  # metinde %0 yazıyor
        assert f"%{short(old.type_accuracy * 100)} → %{short(new.type_accuracy * 100)}" in text
        assert f"{sg(old.gain_recipe)} → {sg(new.gain_recipe)} dB".replace("+", "") in text.replace("+", "")
    for (split, cfg, mode), r in s.iterrows():  # NOTLAR tablosundaki her satır
        sn = {"tune": "AYAR", "test": "TEST"}[split]
        cn = {"eski": "eski (renk yolu kapalı)", "yeni": "yeni (renk gürültüsü yolu)"}[cfg]
        mn = {"resize": "küçültülmüş", "crop": "kırpım"}[mode]
        row = (f"| {sn} | {cn} | {mn} | {int(r.n)} | {int(r.type_correct)}/{int(r.n)} = %{tr(r.type_accuracy * 100, 1)} | "
               f"%{tr(r.ci_low * 100, 1)}–%{tr(r.ci_high * 100, 1)} | {sg(r.gain_recipe)} | {sg(r.gain_fixed_median3)} | {int(r.improved)}/{int(r.n)} |")
        assert row in NOTLAR, row
