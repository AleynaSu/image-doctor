# Image Doctor: Teşhis ve Reçete

Sayısal Görüntü İşleme dersi projesi. Bozuk bir görüntüde **bozulmanın türünü ve şiddetini** klasik özniteliklerle (gürültü, dürtü, bulanıklık, kontrast) tahmin eder ve buna göre **en uygun iyileştirme yöntemini ve parametresini** önerir.

**Araştırma sorusu:** Bozulma türü ve şiddeti klasik öznitelikler ile tahmin edilerek en uygun iyileştirme yöntemi önerilebilir mi? Öneri, sabit tek yönteme göre ne kadar kazandırır?

**Kısa cevap (Kodak24, sentetik bozulmalar):** Reçete, hiçbir şey yapmamaya göre ortalama **+5,58 dB**, sabit tek yönteme (medyan k=3) göre **+1,93 dB** PSNR kazandırıyor ve her görüntüye en iyi yöntemi seçebilen oracle'ın yalnızca 0,29 dB altında kalıyor. Ama bu sayılar iyimser: eşikler ve kurallar aynı 24 görüntüden çıktı. Eşik ve kuralları yalnızca bir yarıdan öğrenip görmediği yarıda test eden 12/12 çapraz doğrulamada tür doğruluğu %97,1, reçete − sabit ise +1,89 dB çıkıyor (aşağıda). Yine de görüntülerin hepsi tek kaynaktan (Kodak24). Ayrıntı ve sınırlılıklar için [NOTLAR.md](NOTLAR.md).

**Gerçek veride sonuç karışık** (ilk ölçümde eşikler ve kurallar bu verilere göre ayarlanmadı; LOL, GoPro ve SIDD-CC'den n=15'er çift): LOL düşük ışıkta tür 15/15 doğru ve reçete 15/15 çiftte PSNR'ı artırdı (+2,27 dB); GoPro hareket bulanıklığında sonuç nötr (−0,15 dB, tür doğruluğu %66,7); SIDD-CC gerçek gürültüde ilk ölçümde teşhis başarısızdı (%6,7) ve reçete −10,77 dB kaybettirdi. Nedeni, gerçek kamera gürültüsünün uzamsal ilişkili olması ve Immerkær tahmincisinin onu düşük ölçmesi (σ̂ medyanı 2,0; eşik 6,16): gürültü teşhis edilemeyince karanlık sahneler düşük kontrast sanılıp CLAHE ile bozuluyor. Bunu düzeltmek için renk (Cr/Cb) kanallarında ek bir gürültü özelliği eklendi (eşik 1,55; Kodak24 ve diğer sentetik sonuçlar, çapraz doğrulama, LOL ve GoPro değişmedi). Aynı 15 SIDD-CC çiftinde tür doğruluğu şimdi (%73,3) ve reçete kazancı −3,83 dB (gürültünün korunduğu kırpımda %93,3 ve +5,27 dB). Asıl sınama, eşik seçimi bitene kadar hiç bakılmayan 15 yeni SIDD-CC TEST çiftidir: tür doğruluğu %0 → %66,7 (küçültülmüşte; %95 aralık %42–85), PSNR kazancı −10,34 → −1,56 dB; reçete hâlâ sabit medyan k=3'ü geçmiyor (−0,98 dB) ve karanlık, referansı da karanlık sahneler CLAHE ile bozulmaya devam ediyor. Örneklem küçük (her sette n=15 çift, güven aralıkları geniş) ve SIDD-CC'nin referansı resmî SIDD'ninkinden farklı olduğundan bu sonuçlar resmî SIDD sonuçlarıyla karşılaştırılamaz. Ayrıntı, kaynak ve lisanslar için [NOTLAR.md](NOTLAR.md).

## Kapsam
- 4 sentetik bozulma (Gauss gürültüsü, tuz-biber, Gauss bulanıklığı, düşük kontrast/karanlık) × 3 şiddet
- 6 iyileştirme yöntemi: Gauss, medyan, bilateral, CLAHE, gamma, unsharp mask
- 24 temiz görüntü (Kodak24), referanssız teşhis özellikleri, kural tabanlı reçete (6 kural)
- Tek sayfalık Streamlit arayüzü. Kapsam dışı: derin öğrenme, model eğitimi, kullanıcı hesabı, veritabanı, video

## Kurulum
Python 3.13 ile geliştirildi ve test edildi (`requirements.txt` sürümleri buna göre sabit).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Kurulum başarısız olursa ya da Python 3.13 değilse: `pip install -r requirements-min.txt` (kodun doğrudan kullandığı 9 paket, sürüm aralıklı).

## Çift tıklayarak çalıştır (Windows)
Komut yazmadan başlatmak için proje klasöründeki **`Image_Doctor.bat`** dosyasına çift tıklayın.

1. **İlk kurulum (bir kez):** yukarıdaki "Kurulum" bölümündeki komutları çalıştırın (`python -m venv .venv`, ortamı etkinleştirme, `pip install -r requirements.txt`; Python 3.13). Kodak24'ü indirmeniz gerekmez: arayüz örnek görüntüleri kütüphaneden alır, "beklenen kazanç" için depodaki `results/experiment_results.csv`'yi kullanır.
2. `Image_Doctor.bat` kendi klasörüne geçer, `.venv` ortamını açar, `streamlit run app\app.py` ile arayüzü başlatır ve varsayılan tarayıcıda açar (adres genellikle `http://localhost:8501`; pencerede "Local URL" satırı gerçek adresi gösterir, tarayıcı açılmazsa onu yazın).
3. Kapatmak için pencerede Ctrl+C'ye basın ya da pencereyi kapatın. Bir hata olursa pencere kapanmaz (`pause`), iletiyi okuyabilirsiniz.
4. `.venv` yoksa (ya da içinde Streamlit kurulu değilse) başlatıcı bunu söyler ve kurulum komutlarını gösterir.
5. Streamlit'in ilk açılıştaki e-posta sorusu ve kullanım istatistiği gönderimi `.streamlit/config.toml`'da kapalıdır (`showEmailPrompt = false`, `gatherUsageStats = false`); ilk açılışta pencere soruda takılmaz.
6. `Image_Doctor.bat` bilerek yalnızca ASCII (aksansız Türkçe) ve CRLF satır sonludur: UTF-8 ile kaydedilmiş Türkçe karakterler Windows `cmd`'de satırları bozabilir. Dosyayı düzenlerseniz Türkçe karakter eklemeyin ve satır sonlarını (CRLF) değiştirmeyin.

## Uygulamayı çalıştırma
```
streamlit run app/app.py
```
Komutu proje klasöründen çalıştırın: turkuaz tema `.streamlit/config.toml`'dan okunur. Sunum için 1920×1080 ekran hedeflenmiştir: %100 yakınlaştırmada başlık, girdi kutusu, üç görüntü ve üç kartın (Teşhis, Reçete, Sonuç) tamamı ilk ekrana sığar; yalnızca dipnot aşağıda kalır. Küçük ekranda tarayıcı yakınlaştırmasını azaltın.

- **Teşhis ve reçete** (varsayılan): örnek görüntü + bozulma seç ya da fotoğraf yükle (yüklenen fotoğraf zaten bozuk kabul edilir). Uygulama tür ve şiddeti bulur, nedenini tek cümleyle açıklar, reçeteyi (yöntem + parametre) yazıp uygular, Kodak24'teki beklenen kazancı gösterir ve sonucu PNG olarak indirmenizi sağlar. Örnek görüntüde PSNR/SSIM, yüklenen fotoğrafta (temiz referans olmadığından) yalnızca referanssız ölçüler gösterilir. Teşhis bir eşiğe %10'dan yakınsa uyarır.
- **Manuel**: bozulma ve yöntemi elle seçip PSNR/SSIM'e bakma.

## Sonuçları baştan üretme
Aşağıdaki komutları proje klasöründe, sırayla çalıştırın. Hepsi deterministiktir (sabit seed): hattı baştan çalıştırınca depodaki `results/` dosyalarının hepsi birebir aynı çıktı (doğrulandı). Süreler 32 çekirdekli bir Windows makinesinde ölçüldü; deney ve karşılaştırma görüntüleri paralel işler.

| # | Komut | Ne yapar | Çıktı | Süre |
|---|---|---|---|---|
| 1 | `python -m src.download_data` | Kodak24'ü `data/clean/` altına indirir (git'te tutulmaz) | `data/clean/kodim01..24.png` | ~20 sn (indirme) |
| 2 | `python -m src.experiments` | 24 görüntü × 4 bozulma × 3 şiddet × (6 yöntem × 3–4 parametre + "hiçbir şey") | `results/experiment_results.csv`, `experiment_summary.csv` | ~4,5 dk |
| 3 | `python -m src.diagnosis` | Özellikleri ölçer, teşhis doğruluğunu ve karışıklık matrislerini yazar | `results/features.csv`, `diagnosis_*.csv` | ~25 sn |
| 4 | `python -m src.recipe` | Reçete kurallarını deney sonuçlarından türetir ve sabit kurallarla karşılaştırır | konsol | ~2 sn |
| 5 | `python -m src.compare` | Hiçbir şey / sabit medyan / reçete (teşhisle) / oracle karşılaştırması | `results/compare.csv`, `compare.png` | ~1 dk |
| 6 | `python -m src.crossval` | 12/12 çapraz doğrulama: eşik ve kuralları bir yarıda öğrenip diğerinde test eder (+100 rastgele bölme) | `results/crossval.csv`, `crossval_fits.csv` | ~1–3 dk (makine yüküne göre) |

İsteğe bağlı: `python -m src.degradations` örnek bozulmuş görüntüleri `results/degraded_examples/` altına kaydeder.

Bağımsız gerçek veri testi (LOL, GoPro, SIDD-CC; 15'er çift; veri git'te yok): `python -m src.download_real_datasets` ardından `python -m src.real_datasets`. İlk ölçümde eşikler ve kurallar bu verilere göre ayarlanmadı (tür doğruluğu %57,8, SIDD-CC %6,7, reçete −2,88 dB); sonra gürültü teşhisine renk özelliği eklendi. Güncel sonuç: tür doğruluğu %80,0 (LOL %100,0, GoPro %66,7, SIDD-CC %73,3) ve reçete PSNR'ı ortalama −0,57 dB; sentetik sonuçlar gerçek bozulmalara hâlâ yalnızca kısmen genelleniyor (ayrıntı, kaynak ve lisanslar NOTLAR.md).

SIDD-CC AYAR/TEST ölçümü (30 yeni çift; renk gürültüsü özelliğinin eski/yeni karşılaştırması): `python -m src.download_real_datasets noise_split` ardından `python -m src.real_noise_split`. Eşik AYAR yarısında seçildi; hiç bakılmayan TEST yarısında tür doğruluğu %0 → %66,7, PSNR kazancı −10,34 → −1,56 dB (ayrıntı NOTLAR.md).

## Testler
```
python -m pytest -q
```
Arayüz testleri (`tests/test_app.py`, Streamlit AppTest) en yavaş olanlardır; hızlı çalıştırmak için `python -m pytest -q --ignore=tests/test_app.py`.

## Klasör yapısı
```
app/app.py           Streamlit arayüzü (Teşhis ve reçete / Manuel)
.streamlit/          arayüz teması (config.toml)
src/
  degradations.py    4 sentetik bozulma x 3 şiddet
  methods.py         6 iyileştirme yöntemi (RGB uint8 -> RGB uint8)
  metrics.py         PSNR/SSIM (referanslı), keskinlik/kontrast/entropi (referanssız)
  diagnosis.py       özellikler, karar ağacı, açıklama, doğruluk ölçümü
  recipe.py          reçete kuralları (deney sonuçlarından türetilir), uygulama
  experiments.py     tüm bozulma x yöntem x parametre deneyi
  compare.py         strateji karşılaştırması ve grafik
  crossval.py        12/12 çapraz doğrulama (eşik ve kurallar görülmeyen yarıda test edilir)
  download_data.py   Kodak24 indirme
  download_real_datasets.py  LOL, GoPro, SIDD-CC'den 15'er çift indirir (bağımsız test)
  real_datasets.py   gerçek veri setlerinde teşhis + reçete testi
  real_noise_split.py  SIDD-CC AYAR/TEST ölçümü (renk gürültüsü özelliği, eski/yeni karşılaştırması)
tests/               her modül için testler
data/clean/          Kodak24 (indirilir, git'te yok)
results/             CSV ve grafikler
NOTLAR.md            bulgular, ölçümler, sınırlılıklar
```

## Ana sonuç
Kodak24, 288 bozulmuş görüntü (24 görüntü × 4 bozulma × 3 şiddet), ortalama PSNR (dB). Kaynak: `results/compare.csv`. "Reçete" sütunu gerçek etiketi **değil**, teşhisin çıktısını kullanır.

| Bozulma | Hiçbir şey | Sabit (medyan k=3) | Reçete | Oracle |
|---|---|---|---|---|
| Gauss gürültüsü | 21,18 | 25,17 | 28,29 | 28,80 |
| Tuz-biber | 18,47 | 29,83 | 29,83 | 29,86 |
| Gauss bulanıklığı | 25,85 | 25,52 | 26,93 | 27,18 |
| Düşük kontrast | 18,35 | 17,93 | 21,12 | 21,47 |
| **Tümü** | **20,96** | **24,61** | **26,54** | **26,83** |

Teşhis doğruluğu: Kodak24'te tür %98,4, tür ve şiddet birlikte %96,5 (eşikler bu görüntülerden çıktığı için iyimser). Eşik ayarında kullanılmayan 7 skimage örnek görüntüsünde tür %94,5, tür ve şiddet %86,8. En sık hata: dar dinamik aralıklı temiz görüntülerin düşük kontrast sanılması. Karşılaştırma grafiği: `results/compare.png`.

## Çapraz doğrulama (iyimserliğin ölçülmesi)
Teşhis eşikleri ve reçete kuralları, sonuçların hesaplandığı aynı 24 görüntüden çıktı. Bunun ne kadar iyimser olduğunu ölçmek için Kodak24 görüntü bazında sabit seed ile ikiye bölündü (12/12). Eşikler ve kurallar yalnızca bir yarıda öğrenildi, diğer yarıda test edildi ve tersi yapıldı; yayındaki eşik ve kurallar kullanılmadı. Kaynak: `results/crossval.csv`.

| Ölçü | Aynı görüntüler (iyimser) | Çapraz doğrulama (12/12) |
|---|---|---|
| Tür doğruluğu | %98,4 | %97,1 |
| Tür ve şiddet doğruluğu | %96,5 | %94,6 |
| PSNR: sabit (medyan k=3) | 24,61 | 24,61 |
| PSNR: reçete | 26,54 | 26,51 |
| PSNR: oracle | 26,83 | 26,83 |
| Reçete − sabit (dB) | +1,93 | +1,89 |

Reçetenin kazancı neredeyse değişmiyor (kurallar iki yarıda da hemen hemen aynı çıkıyor); düşen taraf teşhis doğruluğu, özellikle düşük kontrast. 100 rastgele bölmede reçete sabit yöntemden her seferinde iyi (kazanç +1,88 dB, std 0,03), tür ve şiddet doğruluğu ortalama %93,9 (%87,8–%95,8). Bu ölçüm yalnızca eşik ve kural seçimini sınar: tasarım kararları (özellik tanımları, ızgara) aynı 24 görüntüye bakılarak verildi ve görüntülerin hepsi tek kaynaktan; ayrıntı için NOTLAR.md.

## Sınırlılıklar
Ayrıntılı ve sayılarla: [NOTLAR.md](NOTLAR.md) (Sınırlılıklar bölümü). Özet:
- **Sonuçlar iyimser:** eşikler, reçete kuralları ve "sabit yöntem" seçimi aynı 24 görüntüden çıktı ve aynı görüntülerde test edildi. Çapraz doğrulama bunun eşik ve kural kısmını ölçtü (tür %98,4 → %97,1; tür ve şiddet %96,5 → %94,6); tasarım kararlarından kalan iyimserlik ve başka kaynaklara genelleme ölçülmedi, bağımsız kontrol küçük (7 görüntü).
- **Temiz görüntüye yanlışlıkla dokunulabiliyor:** 24 temiz Kodak görüntüsünün 5'i bozuk sanıldı ve işlendi.
- **Düşük kontrast şiddet ayrımı zayıf:** doğal olarak dar aralıklı görüntüler sıkıştırılmış görüntülerle karışıyor.
- **Yalnızca tek bozulma varsayımı** (karışımlar yok) ve **sentetik, bilinen şiddetli bozulmalar:** gerçek fotoğraflarda teşhis yanılabilir; arayüz bu konuda uyarır.
- Oracle yalnızca denenen ızgaranın en iyisidir; reçete PSNR'a göre türetildi (SSIM'e göre farklı olabilir).
