"""Windows başlatıcısı (Image_Doctor.bat) ve Streamlit ilk açılış ayarı."""
import os
import re
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "Image_Doctor.bat"
README = (ROOT / "README.md").read_text(encoding="utf-8")
windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows toplu iş dosyası")


def _readme_setup_block():
    section = README.split("## Kurulum", 1)[1].split("\n## ", 1)[0]
    return re.search(r"```[a-z]*\n(.*?)```", section, re.S).group(1)


# ---- dosyanın kendisi ----
def test_bat_is_ascii_crlf_without_bom():
    raw = BAT.read_bytes()
    # Türkçe karakter (UTF-8, chcp 65001) cmd'nin 512 baytlık blok sınırlarında satırları bozup yanlış komut çalıştırabilir
    assert all(b < 0x80 for b in raw), "yalnızca ASCII olmalı"
    assert raw.count(b"\r\n") == raw.count(b"\n") > 20, "satır sonları tutarlı CRLF olmalı (etiket/goto için)"
    assert not raw.startswith(b"\xef\xbb\xbf")


def test_gitattributes_keeps_bat_crlf():
    if not (ROOT / ".gitattributes").exists():
        pytest.skip(".gitattributes teslim zip'inde yok (export-ignore); depoda denenir")
    assert re.search(r"^\*\.bat\s+text\s+eol=crlf\s*$", (ROOT / ".gitattributes").read_text(encoding="utf-8"), re.M)


def test_bat_runs_the_required_steps_in_order():
    text = BAT.read_text(encoding="ascii")
    assert text.lstrip().lower().startswith("@echo off")
    cd = text.index('cd /d "%~dp0"')
    activate = text.index(r'call ".venv\Scripts\activate.bat"')
    run = text.index(r"streamlit run app\app.py")
    assert cd < activate < run  # önce klasöre geç, sonra ortamı aç, sonra başlat
    assert "--server.headless false" in text  # tarayıcıyı otomatik aç
    assert text.lower().count("pause") >= 3  # normal çıkışta ve iki hata dalında pencere kapanmasın
    for label in ("no_venv", "no_streamlit"):  # her goto'nun bir etiketi var ve etiketten sonra pencere kapanmadan önce pause gelir
        assert f"goto :{label}" in text and re.search(rf"^:{label}\s*$", text, re.M)
        branch = text.split(f":{label}", 1)[1]
        assert "pause" in branch.split("exit /b 1", 1)[0].lower()


def test_bat_setup_message_matches_readme_setup_commands():
    block, text = _readme_setup_block(), BAT.read_text(encoding="ascii")
    for cmd in ("python -m venv .venv", "pip install -r requirements.txt"):
        assert cmd in block and cmd in text, cmd
    assert r".venv\Scripts\activate" in text  # cmd biçimi (README PowerShell biçimini de gösterir)


def test_readme_documents_the_launcher():
    section = README.split("## Çift tıklayarak çalıştır (Windows)", 1)[1].split("\n## ", 1)[0]
    for needle in ("Image_Doctor.bat", ".venv", "pip install -r requirements.txt", "Ctrl+C", "pause", "showEmailPrompt", "ASCII"):
        assert needle in section, needle
    assert README.index("## Kurulum") < README.index("## Çift tıklayarak çalıştır (Windows)") < README.index("## Uygulamayı çalıştırma")


# ---- Streamlit ayarı ----
def test_config_disables_email_prompt_and_streamlit_recognizes_the_option():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["showEmailPrompt"] is False and cfg["browser"]["gatherUsageStats"] is False
    # seçenek adı kurulu Streamlit sürümünde geçerli mi ve proje kökünden başlatınca config okunuyor mu?
    out = subprocess.run([sys.executable, "-c", "from streamlit import config; print(config.get_option('server.showEmailPrompt'))"],
                         cwd=ROOT, capture_output=True, text=True, timeout=120).stdout.strip()
    assert out == "False"


# ---- başlatıcıyı gerçekten çalıştır ----
def _run_bat(cwd, env=None):
    return subprocess.run(["cmd", "/c", r"echo. | .\Image_Doctor.bat"], cwd=cwd, capture_output=True, timeout=60, env=env)


@windows_only
def test_bat_without_venv_explains_setup_and_exits_with_error(tmp_path):
    (tmp_path / "Image_Doctor.bat").write_bytes(BAT.read_bytes())
    r = _run_bat(tmp_path)
    out = (r.stdout + r.stderr).decode("ascii", "replace")
    assert r.returncode == 1
    for cmd in ("python -m venv .venv", r".venv\Scripts\activate", "pip install -r requirements.txt"):
        assert cmd in out
    assert "Local URL" not in out and "is not recognized" not in out


@windows_only
def test_bat_with_venv_but_without_streamlit_says_packages_missing(tmp_path):
    (tmp_path / "Image_Doctor.bat").write_bytes(BAT.read_bytes())
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv" / "Scripts" / "activate.bat").write_text("@echo off\r\n")  # PATH'i değiştirmeyen sahte etkinleştirme
    env = {"SystemRoot": os.environ["SystemRoot"], "PATH": os.path.join(os.environ["SystemRoot"], "System32")}  # streamlit yok
    r = _run_bat(tmp_path, env)
    out = (r.stdout + r.stderr).decode("ascii", "replace")
    assert r.returncode == 1 and "gerekli paketler kurulu degil" in out and "pip install -r requirements.txt" in out
    assert "Local URL" not in out


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@windows_only
@pytest.mark.skipif(not (ROOT / ".venv" / "Scripts" / "activate.bat").exists(), reason=".venv yok")
def test_bat_really_starts_app_without_email_prompt_and_opens_browser(tmp_path):
    """İlk açılış simülasyonu: boş kullanıcı profili + sahte tarayıcı. E-posta sorusu çıkmamalı, tarayıcı açılmak istenmeli."""
    port = _free_port()
    fake = tmp_path / "fake_browser.bat"
    fake.write_text('@echo off\r\necho %* >> "%~dp0browser_calls.log"\r\n')
    profile = tmp_path / "profile"
    profile.mkdir()
    env = {**os.environ, "USERPROFILE": str(profile), "BROWSER": str(fake), "STREAMLIT_SERVER_PORT": str(port)}
    out_f, err_f = tmp_path / "out.txt", tmp_path / "err.txt"
    with open(out_f, "wb") as fo, open(err_f, "wb") as fe:
        p = subprocess.Popen(["cmd", "/c", r".\Image_Doctor.bat"], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe)
        try:
            url = f"http://localhost:{port}"
            deadline = time.time() + 90
            while time.time() < deadline and f"Local URL: {url}" not in out_f.read_text(errors="replace"):
                assert p.poll() is None, f"başlatıcı erken çıktı: {out_f.read_text(errors='replace')} {err_f.read_text(errors='replace')}"
                time.sleep(0.5)
            else:
                assert f"Local URL: {url}" in out_f.read_text(errors="replace"), "90 sn içinde uygulama başlamadı"
            assert urllib.request.urlopen(f"{url}/_stcore/health", timeout=10).read() == b"ok"
            log = tmp_path / "browser_calls.log"
            for _ in range(20):  # tarayıcıyı açma çağrısı başlangıçtan hemen sonra yapılır
                if log.exists():
                    break
                time.sleep(0.25)
            assert log.exists() and url in log.read_text(), "Streamlit tarayıcıyı açmayı denemedi"
        finally:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    out, err = out_f.read_text(errors="replace"), err_f.read_text(errors="replace")
    assert "Welcome to Streamlit" not in out and "Email:" not in out  # ilk açılış e-posta sorusu yok
    assert "is not recognized" not in out + err  # cmd satır bozulması gibi başlatıcı hataları yok
    assert "Image Doctor baslatiliyor" in out
