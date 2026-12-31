# Notlar

## Bulgular

### Bilateral filtre varsayılan parametreyle Gauss'tan düşük SSIM veriyor

Varsayılan `sigma_color=50` (d=7, sigma_space=50), σ=20 Gauss gürültüsü için yetersiz kalıyor: düz bölgelerdeki gürültüyü Gauss kadar temizlemiyor.

Ölçüm (`tests/test_methods.py::test_bilateral_preserves_edges_better_than_gaussian`): 64×64 yapay basamak kenarı (sol 80, sağ 180), σ=20 Gauss gürültüsü, seed=0.

| Filtre | SSIM | Kenar adım yüksekliği (temiz = 100) |
|---|---|---|
| Bilateral (varsayılan, sigma_color=50) | 0,597 | 99,0 |
| Gauss (σ=1,5) | 0,824 | 86,0 |

Yorum:
- Bilateral kenarı gerçekten daha iyi koruyor (99,0 / 100'e karşı 86,0 / 100). Gauss kenarı yumuşatıyor.
- Buna rağmen SSIM düşük, çünkü SSIM görüntünün büyük çoğunluğunu oluşturan düz bölgelerin gürültüsünden etkileniyor. Bilateral bu bölgelerde gürültüyü yeterince bastırmıyor.
- Sonuç: "bilateral her zaman Gauss'tan iyidir" varsayımı geçerli değil. Bilateral'ın üstünlüğü `sigma_color` değerinin gürültü seviyesine uygun seçilmesine bağlı.

Gerçek görüntüde (astronaut, Gauss gürültüsü şiddet 2, σ=25) PSNR: Gauss (σ=1) 26,80 dB, bilateral (varsayılan) 26,16 dB. Yön aynı: varsayılan bilateral Gauss'a ulaşmıyor.

Raporda kullanım:
- Test sadece kenar adımını karşılaştırıyor. SSIM karşılaştırması ölçüm olarak burada kayıtlı, testte iddia edilmiyor.
- Varsayılan parametreler bilerek değiştirilmedi. Deneyde bilateral'ın `sigma_color` değeri gürültüye göre seçilirse sonucun nasıl değiştiği ayrıca ölçülebilir.
- Reçete kurallarında bilateral'ı seçerken gürültü şiddetini dikkate almak gerekebilir.

Sınırlılık: Bu tek bir yapay görüntü ve tek seed üzerinde ölçüm. Aşağıdaki Kodak24 taraması bunu 24 gerçek görüntüde yeniden ölçüyor.

### Bilateral `sigma_color` taraması (Kodak24, Gauss gürültüsü)

Kaynak: `results/experiment_results.csv` (`python -m src.experiments`). 24 görüntünün ortalaması, hücreler "PSNR dB (SSIM)". Kalın: satırdaki en yüksek PSNR. Bilateral'da d=7, sigma_space=50 sabit. Gürültü σ: şiddet 1 → 10, 2 → 25, 3 → 50.

| Gürültü | Gauss σ=0,5 | Gauss σ=1 | Gauss σ=2 | Bilateral σc=25 | σc=50 (varsayılan) | σc=100 | σc=150 | En iyi bilateral, en iyi Gauss'u geçen görüntü |
|---|---|---|---|---|---|---|---|---|
| 1 (σ=10) | 30,76 (0,791) | 28,32 (0,816) | 25,35 (0,695) | 33,40 (0,878) | **33,47 (0,890)** | 30,86 (0,829) | 29,23 (0,788) | 24 / 24 |
| 2 (σ=25) | 23,93 (0,481) | 26,52 (0,674) | 24,97 (0,662) | 21,69 (0,397) | 25,78 (0,573) | **28,47 (0,726)** | 27,88 (0,721) | 24 / 24 |
| 3 (σ=50) | 18,49 (0,262) | 23,30 (0,471) | **23,74 (0,578)** | 15,03 (0,175) | 16,45 (0,208) | 21,03 (0,349) | 23,50 (0,462) | 11 / 24 |

Bulgular:
- **En iyi `sigma_color` gürültüyle birlikte artıyor:** 50 (σ=10) → 100 (σ=25) → şiddet 3'te 150'ye kadar PSNR hâlâ yükseliyor (15,0 → 16,4 → 21,0 → 23,5). Kabaca gürültü σ'sının 2,5–5 katı aralığında. Izgara kaba olduğundan kesin bir oran çıkarılamaz.
- **Varsayılan σc=50 gürültüye bakmadan seçilirse kaybediyor:** şiddet 2'de Gauss σ=1'in gerisinde (25,78 ve 26,52 dB), şiddet 3'te çok geride (16,45 ve 23,30 dB). Yapay kenar bulgusu 24 gerçek görüntüyle de doğrulandı.
- **Şiddet 3'te bilateral'ın üstünlüğü yok:** en iyi ızgara değeri σc=150, ortalama PSNR 23,50 dB ve Gauss σ=2'nin (23,74 dB) hafifçe altında. SSIM farkı belirgin (0,462 ve 0,578). En iyi bilateral, en iyi Gauss'u 24 görüntünün yalnızca 11'inde geçiyor.
- **Izgara sınırı sorunu şiddet 3'te sürüyor:** 150 hâlâ ızgaranın en büyük değeri ve PSNR hâlâ artıyor. Gerçek optimum 150'nin üstünde olabilir, test edilmedi. Bu yüzden şiddet 3 için "bilateral Gauss'tan kötü" denemez, "taranan aralıkta geçemedi" denir.

Raporda kullanım:
- Bilateral'ın kazancı `sigma_color`'ın gürültü şiddetine göre seçilmesine bağlı. Reçetede bilateral önerilecekse parametresi de gürültü tahmininden türetilmeli. Sabit bir `sigma_color` yetmez.
- Gürültü σ'sı burada biliniyor (sentetik). Gerçek fotoğrafta tahmin edilmesi gerekecek, bu da teşhis aşamasının işi.
- Tek bir ortalama PSNR'a bakıldığı için seed ve görüntü kümesi (Kodak24) sabit. SSIM ve PSNR'a göre kazanan yapılandırma bu üç koşulda aynı.

### Düşük kontrast: kazanan CLAHE, gamma yine kazanmıyor

Dördüncü bozulma (`low_contrast`: kontrast ×0,7/0,5/0,3, parlaklık ×0,9/0,8/0,7) üç şiddette de CLAHE'yi kazanan yaptı (24,52 / 20,77 / 18,43 dB). En iyi `clip_limit` şiddetle artıyor (1 → 2 → 4). Gamma (g=0,7) şiddet 2 ve 3'te hiçbir şey yapmamaktan iyi (19,04 ve 17,11 dB, CLAHE 20,77 ve 18,43), şiddet 1'de zararlı (19,57 dB, hiçbir şey yapmamak 22,76). Gamma hiçbir koşulda birinci olmadı, bu yüzden reçetede yok.

### Çapraz doğrulama (12/12): eşikler ve kurallar görmedikleri görüntülerde

Soru: eşikler ve kurallar aynı 24 görüntüden çıkıp aynı görüntülerde test edildiği için sonuçlar ne kadar iyimser? Kaynak: `python -m src.crossval` (`results/crossval.csv`, öğrenilen eşikler, kurallar ve bölme için `results/crossval_fits.csv`).

Yöntem:
- Kodak24, **görüntü bazında** sabit seed (0) ile ikiye bölündü: A 12, B 12 görüntü (hangileri `crossval_fits.csv`'de). Bir görüntünün 13 koşulunun hepsi aynı yarıdadır; aynı görüntünün farklı bozulmaları eğitim ile test arasında sızmaz.
- Yalnızca eğitim yarısında öğrenilenler: teşhis eşikleri (`diagnosis.fit_thresholds`), reçete kuralları (`recipe.derive_rules`, ≤6 kural) ve en iyi tek yapılandırma. A'dan öğren → B'de test, B'den öğren → A'da test. İki test yarısı birleşince her görüntü, onu görmemiş bir modelle tam bir kez test edilmiş olur ("çapraz doğrulama" sütunu).
- Yayındaki eşikler ve kurallar kullanılmadı ve değiştirilmedi. "Aynı görüntüler" sütunu, aynı yöntemin 24 görüntünün tamamında öğrenilip aynı 24'te test edilmesidir. Bu sütun yayındaki sayılarla birebir aynı çıkıyor (tür %98,4, reçete 26,54 dB); yani değerlendirme düzeneği doğru çalışıyor (testle doğrulanıyor).
- **Eşik çıkarma mantığı kodda ayrı bir fonksiyon değildi:** yayındaki eşikler, depoya girmeyen bir keşif betiğinden çıkıp koda sabit sayı olarak yazılmıştı. Çapraz doğrulama aynı *yöntemi* alt kümede yeniden çalıştırmak zorundaydı, bu yüzden mantığı `diagnosis.best_threshold` ve `diagnosis.fit_thresholds` olarak betikten çıkardım. Çıkarılan yöntem, 24 görüntüde yayındaki 12 eşiğin hepsini yayındaki hassasiyette yeniden üretiyor (test ediliyor). Yani yayındaki sayılar, bu fonksiyonun çıktısının elle yuvarlanmış hali.

| Ölçü | Aynı görüntüler (iyimser) | Çapraz doğrulama (12/12, birleşik) | A→B | B→A |
|---|---|---|---|---|
| Tür doğruluğu | %98,4 | %97,1 | %95,5 | %98,7 |
| Tür ve şiddet doğruluğu | %96,5 | %94,6 | %92,3 | %96,8 |
| Şiddet doğruluğu (tür doğruyken) | %97,9 | %97,2 | %96,4 | %97,9 |
| Temiz görüntüyü temiz bulma | %79,2 | %79,2 | %75,0 | %83,3 |
| Düşük kontrastı bulma | %100,0 | %94,4 | %88,9 | %100,0 |
| PSNR: hiçbir şey | 20,96 | 20,96 | 20,73 | 21,19 |
| PSNR: sabit (medyan k=3) | 24,61 | 24,61 | 24,04 | 25,19 |
| PSNR: reçete | 26,54 | 26,51 | 25,91 | 27,10 |
| PSNR: oracle | 26,83 | 26,83 | 26,24 | 27,41 |
| Reçete − sabit (dB) | +1,93 | +1,89 | +1,87 | +1,91 |
| Reçete − hiçbir şey (dB) | +5,58 | +5,55 | +5,19 | +5,90 |
| Oracle − reçete (dB) | 0,29 | 0,32 | 0,33 | 0,32 |

PSNR sütunları yalnızca bozulmuş görüntüleri kapsar (yarım-yarım düzende her yönde 144, birleşikte 288 görüntü × koşul). "Hiçbir şey", "sabit (medyan k=3)" ve "oracle" eğitimden bağımsızdır; yalnızca değerlendirilen görüntü kümesine bağlıdır (bu yüzden A→B ve B→A farklı, birleşik ise "aynı görüntüler"le aynı). Değişen tek şey teşhis ve reçetedir.

Bulgular:
1. **Teşhis doğruluğu düşüyor, ama az:** tür %98,4 → %97,1, tür ve şiddet %96,5 → %94,6. Hatalı satır sayısı 11'den 17'ye çıktı (312 satır). Yayındaki 11 hatanın hepsi çapraz doğrulamada da var; eklenen 6 hatanın hepsi **düşük kontrast** sınıfında: 4'ü bozulmanın temiz ya da gürültülü sanılması (hepsi şiddet 1: kodim08, 13, 15, 20), 2'si şiddet kayması (kodim09, kodim20). Neden: düşük kontrast tespit eşiği (`dyn_range`) 12 görüntüden öğrenilince oynak: A yarısında 164, B yarısında 176,5, 24 görüntüde 175,5. Diğer eşikler kararlı (dürtü 0,0053 / 0,0053; gürültü 5,86 / 6,16; bulanıklık 0,083 / 0,071 yarıdan yarıya).
2. **Temiz görüntü hataları aşırı uyumdan gelmiyor:** temiz görüntüyü temiz bulma oranı çapraz doğrulamada da %79,2 ve yanlış sınıflanan 5 görüntü aynı (kodim01, 02, 04, 07, 13). Bunlar eşiklerin aynı görüntülere uydurulmasının sonucu değil, görüntülerin kendi özelliği (dar dinamik aralık, yoğun doku). Eşik ayarıyla çözülmüyor.
3. **PSNR neredeyse hiç değişmiyor:** reçete 26,54 → 26,51 dB (−0,04), reçete − sabit +1,93 → +1,89 dB. Tuz-biber ve bulanıklıkta fark yok (bu iki sınıf hatasız bulunuyor); kayıp gürültüde −0,05 dB ve düşük kontrastta −0,09 dB. Neden: kurallar kararlı. A yarısı yayındaki altı kuralı birebir yeniden üretti; B yarısı yalnızca gürültü şiddet 1'de farklı seçti (σc=25, yayındakinde 50). Şiddet gruplamaları (hangi şiddetlerin tek kuralda birleştiği) iki yarıda da aynı.
4. **Sabit yöntem seçimi de aynı verinin yapay ürünü değil:** en iyi tek yapılandırma iki yarıda da bağımsız olarak Medyan k=3 çıktı.
5. **Tek bölme biraz şanslı olabilir:** aynı yöntemle 100 farklı rastgele bölmede (seed 0–99; seed 0 resmî bölmedir) tür doğruluğu ortalama %97,2 (std 0,5; %94,9–%98,1), tür ve şiddet %93,9 (std 1,4; %87,8–%95,8), reçete 26,49 dB (std 0,03), reçete − sabit ortalama +1,88 dB (std 0,03; +1,79…+1,92). Reçete sabit yöntemden 100 bölmenin 100'ünde daha iyi. Resmî bölmenin tür+şiddet doğruluğu (%94,6), ortalamanın biraz üstünde; raporda tek sayı olarak "yaklaşık %94" ve aralığı vermek daha dürüst.

| Bozulma | Reçete PSNR: aynı görüntüler | Reçete PSNR: çapraz | Reçete − sabit: aynı | Reçete − sabit: çapraz |
|---|---|---|---|---|
| Gauss gürültüsü | 28,29 | 28,23 | +3,11 | +3,06 |
| Tuz-biber | 29,83 | 29,83 | +0,00 | +0,00 |
| Gauss bulanıklığı | 26,93 | 26,93 | +1,41 | +1,41 |
| Düşük kontrast | 21,12 | 21,03 | +3,19 | +3,10 |

Çapraz doğrulamanın **çözmediği** şeyler:
- **Aynı kaynak:** Kodak24 ikiye bölünüyor; başka kamera, içerik ve çözünürlükteki fotoğraflar için bilgi vermez. Bağımsız kontrol hâlâ yalnızca skimage'in 7 görüntüsü (tür %94,5, tür+şiddet %86,8).
- **Tasarım kararları yeniden seçilmedi:** özellik tanımları (yeniden-bulandırma σ=1,5, dürtüde uç değer şartı, 1.–99. yüzdelik aralığı), bozulma şiddetleri, parametre ızgarası ve ≤6 kural bütçesi, 24 görüntünün tamamına bakılarak belirlendi ve çapraz doğrulamada sabit tutuldu. Bu tasarım serbestliğinden kalan iyimserlik ölçülmedi; çapraz doğrulama yalnızca eşik değerlerinin ve kural seçiminin aşırı uyumunu ölçüyor.
- **Küçük kümeler:** eğitim yarıları 12 görüntü (yayındaki modelin eğitim kümesinin yarısı), test yarıları da 12. Çapraz doğrulama, yayındaki modelin başarımı için büyük olasılıkla az da olsa karamsar; ama bunu ölçmedik.
- **PSNR ortalamaları yalnızca bozulmuş görüntüleri kapsar:** temiz görüntülere yanlışlıkla işlem uygulamanın zararı PSNR'a girmez (temiz görüntüyü temiz bulma %79,2).
- **Tekrarlı bölmeler bağımsız değil** (aynı 24 görüntüden): std bölmeden bölmeye değişkenliği gösterir, genelleme için güven aralığı değildir.

### Bağımsız gerçek veri testi (LOL, GoPro, SIDD-CC)

**İlk ölçümde** eşikler ve kurallar bu verilere göre **ayarlanmadı**; veri yalnızca bağımsız test için kullanıldı ve sonuçlar çıktıkları gibi raporlanıyor. SIDD-CC başarısızlığı sonradan düzeltilmeye çalışıldı (bu bölümün sonundaki "Gerçek gürültü iyileştirmesi"). **Aşağıdaki 45 çiftlik tablolar ve bulgular o iyileştirmeden sonraki (güncel kodla üretilmiş) sayılardır;** iyileştirme öncesi (ilk) ölçüm: tür doğruluğu %57,8 (LOL %100, GoPro %66,7, SIDD-CC %6,7; kırpımda SIDD %0), reçete PSNR kazancı ortalama −2,88 dB (SIDD-CC −10,77 dB; kırpımda −5,74 dB). Bu ilk sayılar commit `0ba6c70`'taki `results/real_datasets_summary.csv` ve metinde duruyor. Dikkat: LOL ve GoPro, yeni eşiğin gerileme denetiminde kullanıldı (LOL'da renk gürültüsü ≤ 1,08'di; eşik 1,55), yani artık tam bağımsız sayılmazlar. Kaynak: `python -m src.download_real_datasets` ve `python -m src.real_datasets` (`results/real_datasets.csv`, `results/real_datasets_summary.csv`; çift başına önce/sonra montajları `results/real_datasets/` altında, git'te yok).

**Kaynaklar, lisanslar, atıf.** Görüntüler yalnızca bu yerel değerlendirme için indirildi; depoya girmedi ve yeniden dağıtılmadı (`data/real_datasets/` ve türetilen montajlar `results/real_datasets/` `.gitignore`'da).

| Veri seti | İndirilen kaynak | Çift | Lisans (kaynakta yazan) | Atıf |
|---|---|---|---|---|
| LOL (düşük ışık) | Hugging Face `geekyrakshit/LoL-Dataset`, `lol_dataset.zip` içindeki `eval15` (15 test çiftinin tamamı) | 15 | HF kartı: `license: unknown`. Orijinal proje sayfasında (daooshee.github.io/BMVC2018website) lisans metni yok, yalnızca atıf var. **Lisans belirtilmemiş** olarak ele alındı | Wei, Wang, Yang, Liu. *Deep Retinex Decomposition for Low-Light Enhancement*, BMVC 2018 |
| GoPro (hareket bulanıklığı) | Hugging Face `snah/GOPRO_Large`, `GOPRO_Large.zip` içindeki `test` bölümü, `blur` ve `sharp` klasörleri; sıralı çiftlerden eşit aralıkla 15 kare | 15 | HF kartı: `cc-by-4.0`. Orijinal sayfa (seungjunnah.github.io/Datasets/gopro): "GOPRO dataset is released under CC BY 4.0 license" | Nah, Kim, Lee. *Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring*, CVPR 2017 |
| SIDD-CC (gerçek gürültü) | Hugging Face `MhdMohammadi/SIDD-CC`, `SRGB/train/Data`: 115 sahneden eşit aralıkla 15, sahnedeki en küçük indeksli (gürültülü, GT) çifti | 15 | HF kartı: `license: other` ("SIDD kullanım koşulları", SIDD'den türetilmiş). SIDD'nin orijinal sayfası (abdokamel.github.io/sidd): "The dataset and the associated code repositories are under the MIT License" | Abdelhamed, Lin, Brown. *A High-Quality Denoising Dataset for Smartphone Cameras*, CVPR 2018. SIDD-CC için veri kartının verdiği atıf: Mohammadi ve ark., arXiv:2607.11090 (2026) |

İndirme ayrıntıları ve sapmalar:
- LOL ve GoPro zip'lerinin (347 MB ve 9,5 GB) yalnızca gerekli üyeleri HTTP Range istekleriyle okundu; tüm zip indirilmedi.
- **SIDD için istenen "küçük" kaynak bulunamadı:** resmî SIDD-Small'ın sunucusuna (130.63.97.225) erişilemedi (bağlantı zaman aşımı), Hugging Face'te yaptığım aramalarda da küçük bir SIDD sürümü bulamadım. Bunun yerine SIDD-CC kullanıldı: tam çözünürlüklü sRGB (4048×3036; 15 çift = 564,5 MB). SIDD-CC'nin referansı (GT) resmî SIDD'ninkinden farklı: orijinal DNG serilerinden yeniden tahmin edilmiş. Bu yüzden buradaki PSNR değerleri resmî SIDD sonuçlarıyla birebir karşılaştırılamaz.
- Toplam indirme süresi yaklaşık 8 dakika (sınır 20 dakikaydı).

**Protokol.** Birincil: bozuk ve referans görüntü aynı oranla, uzun kenar en çok 768 px olacak şekilde küçültülür (INTER_AREA); teşhis ve reçete yayındaki eşik ve kurallarla uygulanır. Beklenen tür (veri setinden): LOL → düşük kontrast, GoPro → Gauss bulanıklığı, SIDD → Gauss gürültüsü. **Ek analiz (kırpım):** uzun kenarı 768'den büyük çiftlerde (GoPro, SIDD) ölçeklemeden orta 768×768 kırpım; çünkü küçültme gerçek gürültüyü ve bulanıklığı değiştirir (aşağıda görülüyor).

| Veri seti | Çift | Beklenen tür | Tür doğruluğu | %95 aralık | Teşhis dağılımı | PSNR: bozuk | PSNR: reçete | PSNR: sabit medyan | Reçete kazancı | Sabit medyan kazancı | Reçete iyileştirdi | Reçete kötüleştirdi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LOL: düşük ışık | 15 | düşük kontrast | %100,0 | %79,6–%100,0 | düşük kontrast 15 | 7,77 | 10,04 | 7,76 | +2,27 | −0,01 | %100,0 | %0,0 |
| GoPro: hareket bulanıklığı | 15 | Gauss bulanıklığı | %66,7 | %41,7–%84,8 | bulanıklık 10, temiz 5 | 28,29 | 28,15 | 26,77 | −0,15 | −1,52 | %20,0 | %40,0 |
| SIDD-CC: gerçek gürültü | 15 | Gauss gürültüsü | %73,3 | %48,0–%89,1 | gürültü 11, düşük kontrast 4 | 37,03 | 33,20 | 36,81 | −3,83 | −0,22 | %53,3 | %46,7 |
| Hepsi (birincil protokol) | 45 | - | %80,0 | %66,2–%89,1 | düşük kontrast 19, gürültü 11, bulanıklık 10, temiz 5 | 24,36 | 23,79 | 23,78 | −0,57 | −0,59 | %57,8 | %28,9 |
Ek analiz, ölçeklemeden kırpım (yalnızca büyük görüntüler):

| Veri seti | Çift | Beklenen tür | Tür doğruluğu | %95 aralık | Teşhis dağılımı | PSNR: bozuk | PSNR: reçete | PSNR: sabit medyan | Reçete kazancı | Sabit medyan kazancı | Reçete iyileştirdi | Reçete kötüleştirdi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GoPro: hareket bulanıklığı (kırpım) | 15 | Gauss bulanıklığı | %93,3 | %70,2–%98,8 | bulanıklık 14, temiz 1 | 27,34 | 27,16 | 26,77 | −0,18 | −0,58 | %40,0 | %53,3 |
| SIDD-CC: gerçek gürültü (kırpım) | 15 | Gauss gürültüsü | %93,3 | %70,2–%98,8 | gürültü 14, bulanıklık 1 | 29,58 | 34,85 | 32,82 | +5,27 | +3,24 | %93,3 | %6,7 |
| Hepsi (kırpım, yalnızca büyük görüntüler) | 30 | - | %93,3 | %78,7–%98,2 | bulanıklık 15, gürültü 14, temiz 1 | 28,46 | 31,00 | 29,79 | +2,55 | +1,33 | %66,7 | %30,0 |
"Hepsi" satırları yalnızca bilgi içindir: PSNR ölçekleri veri setleri arasında çok farklı ve ortalamayı SIDD'deki büyük kayıp belirliyor.

**Bulgular.** Sentetik bozulmalarda ayarlanan teşhis ve reçete, gerçek bozulmalara iyi genellemedi. Yalnızca LOL'da çalıştı.

1. **LOL (düşük ışık): çalıştı, ama sınırlı.** 15 çiftin 15'i düşük kontrast bulundu (14'ü şiddet 3, 1'i şiddet 2) ve reçete (CLAHE) PSNR'ı hepsinde artırdı (+2,27 dB). Ama gerçek düşük ışık, en koyu sentetik seviyemizin çok ötesinde: LOL bozuk görüntülerinde parlaklık medyanı 15,8 (sentetik şiddet 3'te medyan 74,9), kontrast aralığı medyanı 36 (sentetik şiddet 3: 43–74). Mutlak PSNR 7,8 → 10,0 dB ile hâlâ çok düşük; CLAHE sahneyi aydınlatmıyor, yalnızca yerel kontrastı artırıyor. Ayrıca aynı dedektör **normal ışıklı referansların 7/15'ini (%47) de düşük kontrast sanıyor**. Doğru cevabı, bozulmayı değil, karanlık ya da kısık bir sahneyi tespit ederek veriyor olabilir; SIDD sonucu bunu destekliyor.
2. **GoPro (hareket bulanıklığı): teşhis ölçeğe duyarlı, reçete işe yaramıyor.**
   - Ölçeklemeden (kırpım) tür doğruluğu %93,3 (14/15), 768 px'e küçültülünce %66,7 (10/15). Küçültme hareket bulanıklığının piksel genişliğini azaltıyor ve bulanıklık oranı eşiğin (0,078) altına düşüyor: temiz sanılan 5 çiftte oran 0,032–0,078.
   - Bulanıklık bulunan çiftlerin hepsi şiddet 1. Gerçek bulanıklığın oranı kırpımda (medyan 0,143) sentetik şiddet 1 ile aynı düzeyde (Kodak'ta medyan 0,144, aralık 0,107–0,217), küçültülmüşte (medyan 0,082) tespit eşiğinin (0,078) hemen üstünde. Yani gerçek GoPro bulanıklığı bizim en hafif sentetik bulanıklığımıza denk.
   - **Reçetenin kendisi gerçek hareket bulanıklığında PSNR'ı artırmıyor:** kazanç −0,15 dB (küçültülmüş) ve −0,18 dB (kırpım). Aynı kuralı (Unsharp amount=1) teşhise bakmadan 15 çiftin hepsine uygulasaydık −1,89 ve −0,83 dB olurdu; yani "temiz" kararı, neredeyse net çiftleri zarardan korudu. İzotropik unsharp, yönlü hareket bulanıklığını gidermiyor. Sabit medyan daha kötü (−1,52 ve −0,58 dB).
3. **SIDD-CC (gerçek gürültü): ilk ölçümde teşhis başarısızdı; renk gürültüsü özelliğiyle büyük ölçüde düzeldi.**
   - **İlk ölçüm:** tür doğruluğu %6,7 (1/15), gürültünün korunduğu kırpımda %0 (0/15); çiftlerin 11'i düşük kontrast, 3'ü temiz sanıldı. Neden 1: sRGB'deki gerçek gürültü uzamsal ilişkili; Immerkær kırpımda σ̂ medyanı 2,03 (0,98–3,33) buluyor, eşik 6,16, sentetik şiddet 1 en az 6,17. Neden 2: gürültü eşiği aşılmayınca sıra düşük kontrasta geliyor ve karanlık sahneler CLAHE ile bozuluyor (ortalama −10,77 dB küçültülmüş, −5,74 dB kırpım). Doğru türde yayındaki gürültü kuralları kırpımda +5,96 dB (Bilateral σc=50) ve +6,19 dB (σc=150) kazandırıyordu: sorun teşhisteydi.
   - **Güncel (renk gürültüsü özelliği ekli):** tür doğruluğu %73,3 (11/15, küçültülmüş) ve %93,3 (14/15, kırpım). Reçete kazancı küçültülmüşte −3,83 dB, kırpımda **+5,27 dB (14/15 çiftte iyileşme)**; kırpımda reçete sabit medyanı geçiyor (+5,27 ve +3,24 dB), küçültülmüşte geçmiyor (−3,83 ve −0,22 dB).
   - **Küçültülmüşte kalan 4 hata** (`0001_034`, `0101_049`, `0130_108`, `0142_124`): hâlâ "düşük kontrast" teşhisi ve CLAHE (−15,29, −16,21, −15,57, −19,80 dB). Bu çiftlerde gürültü küçültmeyle silinmiş (renk gürültüsü eşiğin altında); sahne karanlık, ve referansın kendisi de karanlık olduğundan CLAHE ile aydınlatmak PSNR'ı düşürüyor. Kırpımda tek hata `0142_124` (bulanıklık sanıldı, −5,25 dB).
   - **768'e küçültme gerçek gürültüyü büyük ölçüde siliyor:** bozuk görüntünün ortalama PSNR'ı küçültülmüşte 37,0 dB, kırpımda 29,6 dB.
4. **Referansların temiz bulunma oranı:** GoPro net kareleri %100 (küçültülmüş) ve %93 (kırpım), LOL normal ışık %47 (7/15; 5'i **gürültü**, 3'ü düşük kontrast sanıldı), SIDD GT %20 (küçültülmüş) ve %0 (kırpım; 15'i de bulanıklık, GT'ler ortalamayla yumuşatılmış). Dedektör kısık ya da karanlık sahneleri, bozulma olmasa da, işaretliyor. **Yeni renk gürültüsü yolunun bedeli:** iyileştirmeden önce LOL referanslarının 8/15'i temiz bulunuyordu (7/15 düşük kontrast); şimdi 5/15 referans (gerçek kameranın hafif renk gürültüsü olan, temiz kabul edilen fotoğraflar) gürültü sanılıyor. Bu yanlış alarmda reçete hafif (Bilateral σc=50), ama "temiz" fotoğraf için yine de gereksiz işlem.

**En çok yanıldığım örnekler** (`results/real_datasets/<veri seti>/<çift>.png` montajlarında görülebilir):
- SIDD `0142_124` (−19,80 dB), `0101_049` (−16,21), `0130_108` (−15,57), `0001_034` (−15,29): küçültülmüşte hâlâ "düşük kontrast" teşhisi ve CLAHE (ilk ölçümde 11 çiftte; `0160_031` ilk ölçümde −21,70 dB'ydi, şimdi gürültü olarak bulunup +3,38 dB).
- SIDD `0172_049`: gürültü bulundu (küçültülmüşte σ̂=7,09) ama Bilateral **−7,41 dB** (kırpımda aynı çift +4,35 dB): büyük olasılıkla küçültülmüş çiftte gürültü sanılan şey doku.
- GoPro `GOPR0384_11_05_004060`: tür doğru (bulanıklık, şiddet 1) ama Unsharp **−2,37 dB**.
- GoPro `GOPR0396_11_00_000018`, `GOPR0396_11_00_000097`, `GOPR0410_11_00_000177`, `GOPR0854_11_00_000022`, `GOPR0869_11_00_000062`: bulanık çift "temiz" bulundu (küçültülmüş).

**Bu test için sınırlılıklar:**
- **Beklenen tür eşlemesi kaba:** gerçek bozulmalar sentetik sınıflarımızla aynı değil. LOL'daki gerçek düşük ışık, karanlıkla birlikte gürültü de içerir (bizim sınıf kontrast sıkıştırma ve karartma). GoPro bulanıklığı yönlü hareket bulanıklığı, üstelik gerçek optik bulanıklık değil, yüksek hızlı kare dizisinin ortalamasıyla üretilmiş (bizim sınıf izotropik Gauss). SIDD gürültüsü sinyale bağlı, uzamsal ilişkili ve kamera boru hattından geçmiş (bizim sınıf beyaz Gauss). Bu yüzden "yanlış tür" her zaman teşhisin hatası değil, sınıfların uyuşmazlığı da.
- **Küçük örnek:** her sette 15 çift; güven aralıkları geniş (LOL %80–100, GoPro %42–85, SIDD %48–89).
- **Çift seçimi:** LOL = eval15'in tamamı; GoPro ve SIDD için sıralı listeden eşit aralıkla (rastgele değil, elle de seçilmedi).
- **768 px'e küçültme** (istenen protokol) gerçek bozulmayı değiştiriyor; kırpım ek analizi yalnızca 768×768'lik bir pencereye bakıyor (sahnenin küçük bir parçası).
- **PSNR referansa göre:** LOL referansı farklı pozlama ve renk; mutlak PSNR (4–12 dB) ve kazanç dikkatle yorumlanmalı. SIDD-CC'nin GT'si resmî SIDD'ninkiyle aynı değil. GoPro'da gamma düzeltmesiz `blur` klasörü kullanıldı.
- **Tuz-biber bu testte yok** (gerçek veri seti yok). Temiz sınıf için de ayrı bir gerçek temiz veri seti yok; referanslar mükemmel temiz değil.
- İlk ölçümden sonra eşik ve kurallara bakılarak **değişiklik yapıldı** (aşağıdaki renk gürültüsü özelliği; kurallar ve diğer eşikler değişmedi). Bu 45 çift artık tamamen bağımsız test değil: SIDD'nin bu 15 çifti eşik seçiminde kullanılmadı ama daha önce görülmüştü; LOL ve GoPro gerileme denetiminde kullanıldı.

### Gerçek gürültü iyileştirmesi: renk gürültüsü özelliği (dal `gercek-gurultu`)

**Amaç.** SIDD-CC'de teşhisin başarısızlığını düzeltmek (önce: tür doğruluğu %6,7, PSNR −10,77 dB; yalnızca teşhis değiştirilebilir, kurallar ve diğer eşikler değil).

**Protokol.** SIDD-CC'den, ilk testte kullanılan 15 sahne **hariç**, 115 sahnenin kalanından eşit aralıkla 30 yeni çift indirildi (`python -m src.download_real_datasets noise_split`; `data/real_datasets/noise_split/`, git'te yok). Sahneler sıralı olarak dönüşümlü 15 AYAR / 15 TEST'e bölündü (kamera çeşitliliği iki yarıda dengeli). **TEST yarısı, ayar bitene kadar hiç ölçülmedi ve bakılmadı.** AYAR yarısında yöntemler denendi; sonunda tek seferde TEST ölçüldü. Ölçüm: `python -m src.real_noise_split` (`results/real_noise_split.csv`, `results/real_noise_split_summary.csv`).

**AYAR'da denenenler ve elenenler.**
- Düz bloklarda (en düşük gradyanlı %20) çok ölçekli Immerkær tahmini (1×, 2×, 4× küçültme, ölçek düzeltmeli): gerçek gürültüyü ayıramadı; doku, referansta da aynı büyüklükte tahmin veriyor (4× ölçekte gürültülü 1,9–7,4, referans 0,9–7,2: örtüşüyor).
- Gürültü tahminini küçültmeden önce yapmak (arayüz yüklenen fotoğrafı 768 px'e küçültüyor): AYAR çiftlerinde tam çözünürlükte (4048×3036 vb.) gri düzey Immerkær σ̂ 0,7–7,7 (gerçek artık std 1,7–16,7); 15 çiftin 13'ünde yine eşiğin (6,16) altında, yani küçültmek ana neden değil. Ayrıca tüm eşikler 768×512'lik Kodak görüntüleriyle ayarlı; tam çözünürlükte hesaplanan özellikler onlarla karşılaştırılamaz. Bu yüzden denenmedi/benimsenmedi.
- Karanlık + gürültülü görüntüde CLAHE'den önce gürültü azaltma: eklenmedi. AYAR'da asıl kayıp CLAHE'nin kendisinden geliyor (karanlık sahneyi, referansı da karanlık olduğu hâlde, aydınlatıyor: AYAR'da −3 ile −28 dB); gürültü giderme bu kaybı kapatmıyor.
- **Seçilen: renk (Cr/Cb) kanallarında Immerkær tahmini (`chroma_noise`).** Gerçek kamera gürültüsü parlaklıkta zayıf ama renk kanallarında belirgin: AYAR SIDD bozuklarında 0,77–7,0, referanslarında 0,3–1,5; Kodak24 temizde en çok 0,71, düşük kontrastta en çok 0,58, Gauss gürültüsünde (sentetik) en az 5,4 (analitik: bağımsız RGB gürültüsünde ≈ 0,64σ). Kural: gürültü düğümü artık `noise_sigma ≥ 6,16` **veya** `chroma_noise ≥ 1,55`; şiddet yine parlaklık tahminiyle (renk yoluyla bulunan hep şiddet 1: Bilateral σc=50). Eşik 1,55: AYAR'da tespit edilmeyen en büyük değer (1,21) ile tespit edilen en küçük değer (1,88) arasındaki boşluğun ortası; LOL bozuklarının en büyüğü (1,08) bu boşluğun altında kalıyor.

**Gerileme denetimi (özellik eklendikten sonra, hiçbiri değişmedi):** sentetik Kodak24 teşhisi tür %98,4 / tür+şiddet %96,5 (aynı 312 satır); 12/12 çapraz doğrulama tür+şiddet %94,6, reçete − sabit +1,89 dB, 100 bölmede 100/100; LOL tür %100 ve +2,27 dB, GoPro tür %66,7 ve −0,15 dB.

**Sonuç (kırpım = gürültünün korunduğu 768×768 pencere; küçültülmüş = birincil protokol):**

| Yarı | Ayar | Protokol | Çift | Tür doğruluğu | %95 aralık | Reçete PSNR kazancı | Sabit medyan kazancı | Reçete iyileştirdi |
|---|---|---|---|---|---|---|---|---|
| AYAR | eski (renk yolu kapalı) | küçültülmüş | 15 | 0/15 = %0,0 | %0,0–%20,4 | −16,21 | +0,73 | 0/15 |
| AYAR | eski (renk yolu kapalı) | kırpım | 15 | 2/15 = %13,3 | %3,7–%37,9 | −8,54 | +2,99 | 2/15 |
| AYAR | yeni (renk gürültüsü yolu) | küçültülmüş | 15 | 10/15 = %66,7 | %41,7–%84,8 | −4,85 | +0,73 | 9/15 |
| AYAR | yeni (renk gürültüsü yolu) | kırpım | 15 | 10/15 = %66,7 | %41,7–%84,8 | +0,34 | +2,99 | 10/15 |
| TEST | eski (renk yolu kapalı) | küçültülmüş | 15 | 0/15 = %0,0 | %0,0–%20,4 | −10,34 | −0,98 | 0/15 |
| TEST | eski (renk yolu kapalı) | kırpım | 15 | 0/15 = %0,0 | %0,0–%20,4 | −5,12 | +3,05 | 0/15 |
| TEST | yeni (renk gürültüsü yolu) | küçültülmüş | 15 | 10/15 = %66,7 | %41,7–%84,8 | −1,56 | −0,98 | 8/15 |
| TEST | yeni (renk gürültüsü yolu) | kırpım | 15 | 11/15 = %73,3 | %48,0–%89,1 | +2,65 | +3,05 | 11/15 |

**Dürüst okuma.**
- **Teşhis belirgin düzeldi ve TEST'te de tuttu:** küçültülmüşte tür doğruluğu %0 → %66,7 (10/15; %95 aralık %41,7–%84,8), kırpımda %0 → %73,3. Eşik AYAR'dan seçildiği hâlde TEST'te boşluk korundu: 5 yanlışın renk gürültüsü 0,94–1,50 (eşik 1,55; `0078_024` yalnızca 0,05 altında), doğruların en küçüğü 1,60 (`0134_123`, eşiğe %3 yakın: kırılgan).
- **PSNR kazancı da düzeldi ama reçete hâlâ sabit medyanı geçmiyor:** TEST küçültülmüşte −10,34 → −1,56 dB (sabit medyan −0,98 dB), kırpımda −5,12 → +2,65 dB (sabit medyan +3,05 dB). Yani teşhis düzeldi, ama gerçek gürültüde reçetenin sabit tek yönteme üstünlüğü bu ayarlanmamış 15 çiftte gösterilemedi (kırpımda ilk 15 çiftte +5,27 ve +3,24 dB ile geçmişti; örnek küçük ve çift farklı).
- **Kalan hataların yapısı:** teşhis edilemeyen çiftler (TEST'te 5) gürültüsü zaten çok düşük, karanlık, referansı da karanlık sahneler (AYAR'da gerçek artık std 1,7–2,9): onlarda gürültü gidermenin de faydası yok (AYAR'da sabit medyan −6,9 ile −0,1 dB), ama "düşük kontrast" teşhisi CLAHE ile −13 ile −15 dB kaybettiriyor; TEST'in ortalama kaybının kaynağı bu 3 çift (`0005_065`, `0022_035`, `0198_013`). LOL'daki karanlık sahne ile SIDD'deki karanlık sahne yalnızca görüntüden ayrılamıyor (ikisinde de parlaklık ve dinamik aralık çakışıyor): biri için CLAHE doğru (LOL referansı aydınlık), diğeri için yanlış (SIDD referansı da karanlık).
- **Yanlış alarm bedeli:** LOL referanslarının 5/15'i (temiz kabul edilen normal ışıklı fotoğraflar) artık gürültü sanılıyor (öncesinde 0/15); reçete hafif (Bilateral σc=50). Kodak24 temiz görüntülerinde yeni yol hiç yanlış alarm vermedi (en çok 0,71).
- **Sınırlar:** her yarıda n=15 (güven aralıkları geniş); SIDD-CC'nin GT'si resmî SIDD'ninkinden farklı; tek bir eşik tek bir kamera karışımına (S6, IP, GP, N6, G4) bakılarak seçildi; arayüz yükleme akışı gerçek bir kamera fotoğrafıyla denenmedi.

## Teşhis

Kaynak: `python -m src.diagnosis` (`results/features.csv`, `results/diagnosis_*.csv`). Teşhis yalnızca görüntüden yapılır, referans kullanılmaz.

### Özellikler ve kararlar

| Özellik | Tanım | Not |
|---|---|---|
| `noise_sigma` | Immerkær gürültü tahmini, gri düzeyde | Gauss gürültüsü RGB'ye bağımsız eklendiğinden gri düzeyde σ·0,67 görünür (σ=10 için ~6,7) |
| `impulse_ext_ratio` | 3×3 medyandan >100 sapan **ve** üç kanalı da 0/255 olan piksellerin oranı | Önerilen dürtü özelliği |
| `impulse_ratio` | Aynısı, uç değer şartı olmadan (ilk tanım) | Karşılaştırma için saklı |
| `blur_ratio` | Lap.var(Gauss(g, σ=1,5)) / Lap.var(g) | Yeniden-bulandırma oranı |
| `dyn_range` | Gri düzeyin 1.–99. yüzdelik aralığı | Düşük kontrast için |
| `chroma_noise` | YCrCb'de Cr ve Cb kanallarının Immerkær tahminlerinin ortalaması | Gerçek kamera gürültüsü için ek tespit yolu (eşik 1,55; yukarıdaki "Gerçek gürültü iyileştirmesi") |
| `contrast_std`, `brightness` | Gri std, gri ortalama | Teşhiste kullanılmıyor (aşağıda) |

Neden bu tanımlar:
- **Bulanıklık, yeniden-bulandırma oranı σ=1,5:** Ham Laplacian varyansı içeriğe ve kontrasta bağlı. Düşük kontrastlı görüntüler de düşük varyans verdiği için bulanık sanılıyor: en iyi eşikte 240 görüntünün 13'ünü yanlış sınıflıyor. Oranda bu sorun yok (0/240). σ seçimi kritik: σ=1,0'da bulanık L2 ile L3 arası boşluk yalnızca 0,014 (0,776 ve 0,790), σ=1,5'te 0,118. σ=0,7 (yalnızca keşif amaçlı denendi, depoda yok) L2 ile L3'ü karıştırıyor (0,79–0,85 ve 0,83–0,93).
- **Dürtü, uç değer şartı:** Yalnızca medyan farkıyla (>100) boşluk dar: Gauss gürültüsü L3'te en çok 0,0066, tuz-biber L1'de en az 0,0101 (boşluk 0,0035). Uç değer şartıyla 0,0005 ve 0,0101 (boşluk 0,0096).
- **Kontrast, yüzdelik aralığı:** Temiz ile düşük kontrastı ayırmada gri std 8/96, ortalama parlaklık 19/96, `dyn_range` 4/96 hata verdi. Parlaklık bu veride işe yaramıyor.

### Karar ağacı ve eşikler

Sıra: dürtü, bulanıklık, gürültü, düşük kontrast, aksi halde temiz. (Tuz-biber gürültü ve kontrast ölçülerini bozar, gürültü bulanıklık oranını düşürür.)

| Düğüm | Özellik | Tespit | Şiddet 1/2 | Şiddet 2/3 |
|---|---|---|---|---|
| Tuz-biber | `impulse_ext_ratio` | ≥ 0,0053 | 0,0205 | 0,0450 |
| Bulanık | `blur_ratio` | ≥ 0,078 | 0,338 | 0,717 |
| Gauss gürültüsü | `noise_sigma` **veya** `chroma_noise` | ≥ 6,16 **veya** ≥ 1,55 | 12,50 | 22,14 |
| Düşük kontrast | `dyn_range` | < 175,5 | < 122,5 | < 77 |

### Doğruluk (karışıklık matrisleri)

**Kodak24, eşiklerin çıkarıldığı aynı görüntüler (iyimser).** n=312 (24 görüntü × 13 koşul). Tür doğruluğu 0,984; tür ve şiddet birlikte 0,965; türü doğru bulunanlarda şiddet doğruluğu 0,979.

| gerçek \ tahmin | temiz | gürültü | tuz-biber | bulanık | düşük kontrast |
|---|---|---|---|---|---|
| temiz | 19 | 1 | 0 | 0 | 4 |
| gürültü | 0 | 72 | 0 | 0 | 0 |
| tuz-biber | 0 | 0 | 72 | 0 | 0 |
| bulanık | 0 | 0 | 0 | 72 | 0 |
| düşük kontrast | 0 | 0 | 0 | 0 | 72 |

Şiddet (türü doğru bulunanlar): şiddet 1 → 92 doğru, 4 tanesi 2 sanıldı; şiddet 2 → 94 doğru, 1 tanesi 1, 1 tanesi 3 sanıldı; şiddet 3 → 96/96. Gürültü, tuz-biber ve bulanıklıkta şiddet hatası yok; 6 şiddet hatasının hepsi düşük kontrastta.

**Bağımsız kontrol: skimage örnek görüntüleri** (astronaut, camera, coffee, chelsea, rocket, coins, moon; eşik ayarında kullanılmadı). n=91. Tür doğruluğu 0,945; tür ve şiddet birlikte 0,868; şiddet doğruluğu 0,915.

| gerçek \ tahmin | temiz | gürültü | tuz-biber | bulanık | düşük kontrast |
|---|---|---|---|---|---|
| temiz | 4 | 0 | 0 | 0 | 3 |
| gürültü | 0 | 21 | 0 | 0 | 0 |
| tuz-biber | 0 | 0 | 21 | 0 | 0 |
| bulanık | 0 | 0 | 0 | 21 | 0 |
| düşük kontrast | 0 | 0 | 0 | 2 | 19 |

Hatalar `chelsea` (temiz → düşük kontrast, `dyn_range`=154), `rocket` (174) ve `moon` (83, çok pürüzsüz ve doğal olarak dar aralıklı) görüntülerinde toplanıyor. `moon`'da düşük kontrast L2 ve L3 ayrıca bulanık sanıldı (görüntü zaten pürüzsüz).

## Reçete

Kaynak: `python -m src.recipe`. Kurallar elle seçilmedi: `derive_rules`, `results/experiment_results.csv`'deki ortalama PSNR'dan türetir. Her bozulma türü için şiddet düzeyleri bitişik gruplara bölünebilir. Her grup için grup içi ortalama PSNR'ı en yüksek (yöntem, parametre) alınır. Toplam ≤6 kural koşuluyla, her koşuldaki en iyi PSNR'a göre toplam kaybı en az olan gruplama seçilir. `tests/test_recipe.py`, sabit `RULES`'ın CSV'den yeniden türetilen kurallarla aynı olduğunu doğrular.

| Kural | Teşhis | Yöntem | Birleştirme kaybı |
|---|---|---|---|
| 1 | tuz-biber (1–3) | Medyan k=3 | 0 |
| 2 | gürültü 1 | Bilateral σc=50 | 0 |
| 3 | gürültü 2–3 | Bilateral σc=150 | 0,59 (L2) + 0,24 (L3) dB |
| 4 | bulanık (1–3) | Unsharp amount=1 | 0,58 (L2) + 0,16 (L3) dB |
| 5 | düşük kontrast 1–2 | CLAHE clip=1 | 0,31 (L2) dB |
| 6 | düşük kontrast 3 | CLAHE clip=4 | 0 |

Toplam birleştirme kaybı 1,88 dB (12 koşulun toplamı; ilk tahmin ettiğim gruplama 4,76 dB kaybediyordu). Temiz teşhis edilen görüntüye kural uygulanmaz, görüntü aynen döner. Gamma hiçbir kuralda yok.

## Karşılaştırma

Kaynak: `python -m src.compare` (`results/compare.csv`, `results/compare.png`, `results/compare_per_image.csv`). Strateji (b) gerçek etiketi **değil** teşhisin çıktısını kullanır; sabit yöntem ve oracle aynı koşullarda deney tablosuyla birebir tutarlı (kod bunu doğrular). Oracle: deneydeki 19 adayın içinden görüntü başına en yüksek PSNR'lı olanı (ızgara dışına çıkmaz).

Ortalama PSNR (dB), Kodak24, 288 bozulmuş görüntü:

| Bozulma | Hiçbir şey | Sabit (medyan k=3) | Reçete | Reçete, gerçek etiketle | Oracle |
|---|---|---|---|---|---|
| Gauss gürültüsü | 21,18 | 25,17 | 28,29 | 28,29 | 28,80 |
| Tuz-biber | 18,47 | 29,83 | 29,83 | 29,83 | 29,86 |
| Gauss bulanıklığı | 25,85 | 25,52 | 26,93 | 26,93 | 27,18 |
| Düşük kontrast | 18,35 | 17,93 | 21,12 | 21,14 | 21,47 |
| **Tümü** | **20,96** | **24,61** | **26,54** | **26,55** | **26,83** |

Ortalama SSIM (tümü): hiçbir şey 0,589; sabit 0,711; reçete 0,811; oracle 0,819.

Bulgular:
- **Reçete, sabit yönteme göre ortalama +1,93 dB kazandırıyor** (26,54 ve 24,61). Hiçbir şey yapmamaya göre +5,58 dB. Sabit yöntem de hiçbir şey yapmamaya göre +3,65 dB. Kazancı tuz-biberden (+11,37 dB) ve gürültüden (+3,99 dB) geliyor; bulanıklıkta ve düşük kontrastta kayıpta.
- **Kazanç türe bağlı:** gürültüde +3,11, düşük kontrastta +3,19, bulanıklıkta +1,41, tuz-biberde 0,00 dB (iki strateji de medyan). Medyan bulanıklıkta ve düşük kontrastta hiçbir şey yapmamaktan **kötü** (−0,33 ve −0,42 dB ortalama).
- **Reçete, sabit→oracle farkının %87'sini kapatıyor** (1,93 / 2,22 dB). Oracle ile reçete arasında yalnızca 0,29 dB kalıyor.
- **Teşhis hatasının maliyeti ihmal edilebilir** (bozulmuş görüntülerde): gerçek etiketle 26,55, teşhisle 26,54 dB. Bozulmuş 288 görüntünün hepsinin türü doğru bulundu.
- **Asıl kayıp temiz görüntülerde:** reçete 24 temiz görüntünün 19'una dokunmadı. 5'ine yanlışlıkla işlem uyguladı: 4'ü (kodim01, 02, 04, 07) düşük kontrast sanılıp CLAHE clip=1 aldı (PSNR 23,4–24,7 dB), 1'i (kodim13) gürültülü sanılıp Bilateral σc=50 aldı (32,0 dB). Karşılaştırma için sabit medyan 24 temiz görüntünün hepsini bozuyor (30,51 dB, SSIM 0,879). Reçetede temiz görüntülerin ortalama SSIM'i 0,983.
- **Oracle PSNR'a göre seçildiği için SSIM'de reçeteden düşük çıkabiliyor** (düşük kontrastta oracle 0,916, reçete 0,934). Raporda "en iyi" hangi ölçüye göre söyleniyorsa belirtilmeli.

## Sınırlılıklar

1. **Eşikler ve doğruluk iyimser.** Teşhis eşikleri, kural gruplaması ve "tek sabit yöntem" seçimi (medyan k=3) aynı 24 Kodak görüntüsünden çıktı ve aynı görüntülerde test edildi. %98,4 tür, %96,5 tür+şiddet doğruluğu bu yüzden gerçek genellemeyi göstermez. Bu iyimserliği üç bağımsız ölçüm sınadı: (a) skimage'in 7 örnek görüntüsü: tür %94,5, tür ve şiddet %86,8 (küçük örnek; hatalar 3 görüntüde toplandığı için varyans yüksek); (b) yarım-yarım çapraz doğrulama (Bulgular bölümü), eşik ve kural seçimindeki iyimserliği ölçtü: tür %98,4 → %97,1, tür ve şiddet %96,5 → %94,6, reçete − sabit +1,93 → +1,89 dB. Tasarım kararlarından (özellik tanımları, ızgara) kalan iyimserlik hâlâ ölçülmedi; (c) **gerçek bağımsız veri setleri (LOL, GoPro, SIDD-CC; Bulgular bölümü): genelleme zayıf çıktı:** tür doğruluğu %57,8 (LOL %100, GoPro %66,7, SIDD-CC %6,7), reçete PSNR'ı ortalama −2,88 dB. Gerçek gürültü hiç teşhis edilemedi ve karanlık sahneler düşük kontrast sanılıp CLAHE ile bozuldu; gerçek hareket bulanıklığında reçetenin kendisi işe yaramadı. İlk ölçümden sonra yalnızca gürültü teşhisine bir tespit yolu eklendi (renk gürültüsü, eşik 1,55; ayrı bir AYAR/TEST bölünmesiyle: SIDD-CC TEST'te tür doğruluğu %0 → %66,7, PSNR −10,34 → −1,56 dB; ayrıntı Bulgular bölümünde); kurallar ve diğer eşikler değişmedi. Gerçek veride reçete hâlâ sabit medyan k=3'ü geçmiyor. Yukarıdaki %57,8 ve −2,88 dB ilk ölçümün sayıları.
2. **Temiz / gürültü sınırı kırılgan.** Dokulu bir temiz görüntü (kodim13) Immerkær ile 8,77 ölçüyor, Gauss L1'in en küçüğü 6,17. Seçilen eşik 6,16'da bu görüntü gürültülü sanılıyor. Düşük kontrast L1'de en yüksek tahmin 6,151, eşiğin yalnızca 0,009 altında; bu marj tesadüfen tutuyor. Immerkær doku ile gürültüyü ayıramıyor; MAD ve 25. yüzdelik varyantları da çakışmayı gidermedi (keşif amaçlı denendi, depoda yok).
3. **Düşük kontrast şiddet ayrımı zayıf.** `dyn_range` görüntü içeriğine bağlı: aralıklar çakışıyor (şiddet 1 için 99–173, şiddet 2 için 72–124, şiddet 3 için 43–74). Eşiklerde L1/L2 5/48, L2/L3 1/48 hata. Doğal olarak dar aralıklı görüntüler (Kodak'ta 01, 02, 04, 07; skimage'te chelsea, rocket, moon) hem temiz → düşük kontrast hem şiddet hataları üretiyor. Bu ayrım yalnızca görüntüden, "doğal olarak mı dar, sıkıştırılmış mı" bilgisi olmadan çözülemez.
4. **Tek bozulma varsayımı.** Her görüntüde yalnızca bir bozulma var. Bozulma karışımları (gürültü + bulanıklık gibi) ve JPEG gibi başka bozulmalar kapsam dışı; teşhis ağacı bunlara hazır değil.
5. **Bozulma parametreleri bilinen ve sentetik.** Eşikler ve kurallar bu üç şiddet düzeyi için ayarlı. Gerçek bozulmanın şiddeti bu üç noktanın arasına düşebilir ya da dışında kalabilir (LOL'daki gerçek düşük ışık, en koyu sentetik seviyeden çok daha karanlık). Teşhis ve reçete hattı 45 gerçek çiftle denendi (Bulgular bölümü; genelleme zayıf). Arayüzün fotoğraf yükleme akışı ise yalnızca sentetik olarak bozulmuş görüntülerle denendi (otomatik testler ve tarayıcıda elle); bir kamera fotoğrafı ya da bu gerçek veri setlerinin görüntüleri arayüz üzerinden denenmedi (aynı teşhis ve reçete kodu `src.real_datasets` ile çalıştırıldı).
6. **Oracle gerçek üst sınır değil.** Yalnızca deneydeki 19 adayın en iyisi. Izgara dışında daha iyi parametre olabilir (bilateral σc=150 şiddet 3'te hâlâ ızgara sınırında).
7. **Reçete PSNR'a göre türetildi.** SSIM'e göre en iyi yapılandırma düşük kontrastta (3 koşulun 3'ünde) farklı. Başka ölçüt başka kural getirir.
8. **Sentetik deneyde tek seed.** Seed görüntü sırası (0–23), her koşulda tek tekrar; PSNR ve SSIM ortalamaları için güven aralığı hesaplanmadı. (Çapraz doğrulamada 100 rastgele bölme, gerçek veri doğruluklarında Wilson aralığı hesaplandı.)
