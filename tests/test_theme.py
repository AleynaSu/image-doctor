"""Streamlit teması (.streamlit/config.toml): geçerli ve okunaklı mı?"""
import re
import tomllib


from src import experiments as ex

CONFIG = ex.ROOT / ".streamlit" / "config.toml"


def _theme():
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))["theme"]


def _lum(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_theme_is_light_and_colors_are_valid_hex():
    t = _theme()
    assert t["base"] == "light"
    for key in ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"):
        assert re.fullmatch(r"#[0-9a-fA-F]{6}", t[key]), key


def test_text_is_readable_on_every_surface():
    t = _theme()
    for surface in (t["backgroundColor"], t["secondaryBackgroundColor"], "#ffffff"):  # sayfa, ikincil, kart
        c = contrast(t["textColor"], surface)
        print(f"\n  [kontrast] metin {t['textColor']} / {surface} = {c:.1f}:1")
        assert c >= 7.0  # WCAG AAA


def test_primary_color_is_readable_as_text_and_as_button_fill():
    t = _theme()
    on_white = contrast(t["primaryColor"], "#ffffff")  # düğme zemini + beyaz yazı ve beyaz zeminde vurgu metni
    print(f"\n  [kontrast] birincil {t['primaryColor']} / beyaz = {on_white:.1f}:1")
    assert on_white >= 4.5  # WCAG AA (normal metin)
    assert contrast(t["primaryColor"], t["backgroundColor"]) >= 4.0


def test_theme_is_turquoise_ish():
    """Sakin turkuaz/mavi ton: birincil renkte yeşil ve mavi kanalı kırmızıdan belirgin büyük."""
    p = _theme()["primaryColor"]
    r, g, b = (int(p[i:i + 2], 16) for i in (1, 3, 5))
    assert g > r + 40 and b > r + 40
