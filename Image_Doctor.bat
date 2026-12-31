@echo off
rem Image Doctor baslatici: cift tiklayinca arayuzu acar (Windows).
rem Dosya bilerek yalnizca ASCII: UTF-8 (chcp 65001) toplu dosyalarda cmd, 512 baytlik blok sinirlarinda
rem satirlari bozup yanlis komut calistirabiliyor. Turkce karakter eklemeyin.
rem Ilk kurulum icin README'deki "Kurulum" bolumune bakin.
setlocal
cd /d "%~dp0"
title Image Doctor

if not exist ".venv\Scripts\activate.bat" goto :no_venv
call ".venv\Scripts\activate.bat"
where streamlit >nul 2>nul
if errorlevel 1 goto :no_streamlit

echo.
echo  Image Doctor baslatiliyor...
echo  Tarayici birkac saniye icinde otomatik acilir. Acilmazsa asagida yazan "Local URL" adresini tarayiciya yazin.
echo  Kapatmak icin bu pencerede Ctrl+C'ye basin.
echo.
streamlit run app\app.py --server.headless false
set "CODE=%errorlevel%"

echo.
echo  Image Doctor durdu (cikis kodu %CODE%). Bir hata olduysa yukaridaki iletiyi okuyun.
pause
exit /b %CODE%

:no_venv
echo.
echo  Image Doctor: ilk kurulum gerekli
echo  ------------------------------------------------------------------
echo  Bu klasorde ".venv" sanal ortami yok. Kurulum icin bu klasorde bir komut
echo  istemi (cmd) acip sirayla sunlari calistirin:
echo.
echo      python -m venv .venv
echo      .venv\Scripts\activate
echo      pip install -r requirements.txt
echo.
echo  (Python 3.13 ile gelistirildi.) Kurulum bitince bu dosyaya tekrar cift tiklayin.
echo.
pause
exit /b 1

:no_streamlit
echo.
echo  Image Doctor: gerekli paketler kurulu degil
echo  ------------------------------------------------------------------
echo  ".venv" var ama icinde Streamlit yok. Bu klasorde bir komut istemi (cmd) acip
echo  sirayla sunlari calistirin:
echo.
echo      .venv\Scripts\activate
echo      pip install -r requirements.txt
echo.
echo  Kurulum bitince bu dosyaya tekrar cift tiklayin.
echo.
pause
exit /b 1
