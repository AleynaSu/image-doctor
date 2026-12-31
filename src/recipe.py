"""Reçete: teşhis (tür, şiddet) -> yöntem + parametre.

Kurallar tahmin değil, results/experiment_results.csv'deki ortalama PSNR'dan türetilir (`derive_rules`).
Aşağıdaki RULES sabiti bu türetmenin çıktısıdır; tests/test_recipe.py CSV'den yeniden türetip eşitliği doğrular.
Temiz teşhis edilen görüntüye dokunulmaz (kural yok -> görüntü aynen döner).

Çalıştırma:  python -m src.recipe   (kuralları ve birleştirme kayıplarını yazdırır)
"""
import itertools
from collections import namedtuple

import cv2
import pandas as pd

from src import diagnosis, methods, metrics

Rule = namedtuple("Rule", "kind levels method param value")

MAX_RULES = 6
# Şiddet düzeylerinin birleştirilebileceği bitişik gruplamalar
SEGMENTATIONS = (((1, 2, 3),), ((1,), (2, 3)), ((1, 2), (3,)), ((1,), (2,), (3,)))

# derive_rules(results/experiment_results.csv) çıktısı (Kodak24, ana ölçüt PSNR)
RULES = (
    Rule("salt_pepper", (1, 2, 3), "Medyan", "ksize", 3),
    Rule("gaussian_noise", (1,), "Bilateral", "sigma_color", 50.0),
    Rule("gaussian_noise", (2, 3), "Bilateral", "sigma_color", 150.0),
    Rule("gaussian_blur", (1, 2, 3), "Unsharp mask", "amount", 1.0),
    Rule("low_contrast", (1, 2), "CLAHE", "clip_limit", 1.0),
    Rule("low_contrast", (3,), "CLAHE", "clip_limit", 4.0),
)


def parse_config(method, param):
    """('Medyan', 'ksize=3') -> ('Medyan', 'ksize', 3)"""
    name, value = param.split("=")
    return method, name, int(value) if name == "ksize" else float(value)


def derive_rules(results, max_rules=MAX_RULES):
    """Deney sonuçlarından kural listesi ve toplam pişmanlık (dB) türetir.

    Her bozulma türü için şiddet düzeyleri bitişik gruplara bölünebilir; her grup için grup içi
    ortalama PSNR'ı en yüksek (yöntem, parametre) seçilir ("none" de aday). Toplam kural sayısı
    <= max_rules olacak şekilde, her koşulda ulaşılabilecek en iyi PSNR'a göre toplam kaybı (pişmanlık)
    en az olan gruplama seçilir; eşitlikte daha az kural.
    """
    df = results.copy()
    df["config"] = df["method"].where(df["method"] == "none", df["method"] + " " + df["param"])
    mean = df.groupby(["degradation", "level", "config"])["psnr"].mean()
    kinds = sorted(df["degradation"].unique())

    def best_for(kind, seg):
        sums = sum(mean[(kind, lv)] for lv in seg)  # config -> toplam PSNR
        cfg = sums.idxmax()
        regret = sum(mean[(kind, lv)].max() - mean[(kind, lv)][cfg] for lv in seg)
        return cfg, regret

    options = {k: [[(seg, *best_for(k, seg)) for seg in segmentation] for segmentation in SEGMENTATIONS] for k in kinds}
    best = None
    for combo in itertools.product(*[range(len(SEGMENTATIONS))] * len(kinds)):
        chosen = [options[k][i] for k, i in zip(kinds, combo)]
        n_rules = sum(1 for c in chosen for _, cfg, _ in c if cfg != "none")  # "none" kural üretmez
        if n_rules > max_rules:
            continue
        regret = sum(r for c in chosen for _, _, r in c)
        key = (round(regret, 9), n_rules)
        if best is None or key < best[0]:
            best = (key, chosen)
    rules = []
    for k, chosen in zip(kinds, best[1]):
        for seg, cfg, _ in chosen:
            if cfg == "none":
                continue
            method, param = cfg.rsplit(" ", 1)  # yöntem adı boşluk içerebilir ("Unsharp mask")
            m, p, v = parse_config(method, param)
            rules.append(Rule(k, tuple(seg), m, p, v))
    return rules, best[0][0]


def prescribe(kind, level, rules=None):
    """(tür, şiddet) için kural; temiz ya da kuralsız ise None. `rules` verilmezse yayındaki RULES."""
    for r in (RULES if rules is None else rules):
        if r.kind == kind and level in r.levels:
            return r
    return None


def apply_rule(img, rule):
    """Kuralı uygular; kural yoksa (temiz) girdinin kopyasını döndürür."""
    if rule is None:
        return img.copy()
    return methods.METHODS[rule.method]["fn"](img, **{rule.param: rule.value})


def rule_text(rule):
    """'Medyan ksize=3' biçiminde yöntem + parametre; kural yoksa None."""
    return None if rule is None else f"{rule.method} {rule.param}={rule.value:g}"


def expected_gain(results, kind, level):
    """Deney tablosundan (Kodak24) bu teşhisin reçetesinin ortalama PSNR kazancı.

    results: experiment_results.csv tablosu. (kind, level) koşulundaki görüntülerde reçetenin yapılandırması
    ile "hiçbir şey" ve sabit medyan k=3 karşılaştırılır. Temiz ya da kuralsız teşhiste None.
    """
    rule = prescribe(kind, level)
    if rule is None:
        return None
    g = results[(results["degradation"] == kind) & (results["level"] == level)]
    rec = g[(g["method"] == rule.method) & (g["param"] == f"{rule.param}={rule.value:g}")]
    none = g[g["method"] == "none"]
    fixed = g[(g["method"] == "Medyan") & (g["param"] == "ksize=3")]
    if rec.empty or none.empty or fixed.empty:
        return None
    r, n, x = float(rec["psnr"].mean()), float(none["psnr"].mean()), float(fixed["psnr"].mean())
    return {"n": int(rec["image"].nunique()), "recipe_psnr": r, "none_psnr": n, "fixed_psnr": x,
            "gain_none": r - n, "gain_fixed": r - x}


def _levels_text(levels):
    return str(levels[0]) if len(levels) == 1 else f"{levels[0]}–{levels[-1]}"


def selection_summary(results, kind, level):
    """Reçetenin Kodak24 deneyinden nasıl seçildiğinin sayıları (hepsi `results` tablosundan hesaplanır).

    n_configs / n_methods: bu (tür, şiddet) için denenen yöntem+parametre yapılandırması / yöntem sayısı ("hiçbir şey" hariç).
    best_over_rule_levels: kuralın kapsadığı şiddetlerin ortalama PSNR'ında kural yapılandırması gerçekten en yüksek mi?
    best_here_*: yalnızca bu şiddette en yüksek ortalama PSNR'lı yapılandırma (birleşik kuralda seçilenden farklı olabilir).
    """
    rule = prescribe(kind, level)
    if rule is None:
        return None
    g = results[(results["degradation"] == kind) & (results["level"] == level)]
    tried = g[g["method"] != "none"]
    if tried.empty:
        return None
    cfg = (rule.method, f"{rule.param}={rule.value:g}")
    per_here = tried.groupby(["method", "param"])["psnr"].mean()
    if cfg not in per_here.index:
        return None
    gl = results[(results["degradation"] == kind) & results["level"].isin(rule.levels)]
    per_rule_levels = gl.groupby(["method", "param"])["psnr"].mean()  # "none" da aday (derive_rules ile aynı)
    best_here = per_here.idxmax()
    return {
        "n_configs": len(per_here), "n_methods": tried["method"].nunique(), "n_images": int(tried["image"].nunique()),
        "rule_levels": rule.levels, "merged": len(rule.levels) > 1, "config": f"{cfg[0]} {cfg[1]}",
        "chosen_psnr": float(per_here[cfg]),
        "best_over_rule_levels": per_rule_levels.idxmax() == cfg,
        "best_here_config": f"{best_here[0]} {best_here[1]}", "best_here_psnr": float(per_here[best_here]),
        "best_here_is_chosen": best_here == cfg,
    }


def explain_selection(results, kind, level):
    """"Reçete nasıl seçildi?" metni. Temiz için sonuç tablosu gerekmez; tablo yoksa ya da özet çıkmazsa None."""
    if prescribe(kind, level) is None:
        return "Bozulma bulunamadığı için reçete yok."
    if results is None:
        return None
    s = selection_summary(results, kind, level)
    if s is None:
        return None
    intro = f"{s['n_configs']} yapılandırma ({s['n_methods']} yöntem) {s['n_images']} görüntüde denendi"
    if not s["merged"]:
        return (f"Kodak24 deneyinde bu bozulma ve şiddet için {s['n_configs']} yöntem/parametre yapılandırması "
                f"({s['n_methods']} yöntem) {s['n_images']} görüntüde denendi; ortalama PSNR'ı en yüksek olan seçildi: "
                f"{s['config']} ({s['chosen_psnr']:.2f} dB).")
    text = (f"Kodak24 deneyinde bu bozulma için {intro}. Şiddet {_levels_text(s['rule_levels'])} tek kuralda birleştirildi "
            f"(en çok {MAX_RULES} kural); bu şiddetlerin ortalama PSNR'ında en yüksek olan seçildi: {s['config']}.")
    if not s["best_here_is_chosen"]:
        text += (f" Bu şiddette tek başına en iyisi {s['best_here_config']} ({s['best_here_psnr']:.2f} dB); "
                 f"seçilen {s['chosen_psnr']:.2f} dB verir.")
    return text


def to_png(img):
    """RGB uint8 görüntüyü PNG baytlarına çevirir (kayıpsız; RGB sırası korunur)."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG kodlanamadı")
    return buf.tobytes()


def apply_recipe(img):
    """(iyileştirilmiş görüntü, (tür, şiddet), kural). Temiz teşhis edilirse girdinin kopyası döner."""
    kind, level = diagnosis.diagnose(img)
    rule = prescribe(kind, level)
    return apply_rule(img, rule), (kind, level), rule


def analyze(img, reference=None):
    """Arayüz için tek giriş: teşhis, reçete, uygulama ve ölçüler.

    reference verilirse (temiz referans, yalnızca örnek görüntüde) PSNR/SSIM; verilmezse yalnızca
    referanssız ölçüler (keskinlik, kontrast, entropi) öncesi/sonrası hesaplanır.
    """
    f = diagnosis.features(img)
    kind, level = diagnosis.diagnose_features(f)
    rule = prescribe(kind, level)
    out = apply_rule(img, rule)
    res = {"features": f, "kind": kind, "level": level, "rule": rule, "config": rule_text(rule),
           "untouched": rule is None, "output": out}
    if reference is not None:
        pair = lambda x: (metrics.psnr(reference, x), metrics.ssim(reference, x))
        res["scores"] = {"recipe": pair(out), "fixed_median3": pair(methods.median(img, ksize=3)), "none": pair(img)}
    else:
        noref = lambda x: {"sharpness": metrics.sharpness(x), "contrast": metrics.contrast(x), "entropy": metrics.entropy(x)}
        res["noref"] = {"before": noref(img), "after": noref(out)}
    return res


def main():
    from src import experiments as ex

    df = pd.read_csv(ex.RESULTS_CSV)
    rules, regret = derive_rules(df)
    print(f"{len(rules)} kural, toplam birleştirme kaybı: {regret:.3f} dB (koşul başına toplam)")
    for r in rules:
        print(f"  {r.kind:15s} şiddet {r.levels} -> {r.method} {r.param}={r.value:g}")
    print("\nSabit RULES ile aynı mı:", set(rules) == set(RULES))


if __name__ == "__main__":
    main()
