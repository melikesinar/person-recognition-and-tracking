# Faz 5 Raporu: Boy (vücut uzunluğu) ipucu

**Tek cümlede:** Kalibre edilmiş kameralarda kişinin gerçek boyunu (cm) kutusundan hesaplayıp kimlik kararına küçük bir puan cezası olarak ekledik. WILDTRACK'te sistem bir numara verdiğinde doğru olma oranı **%55.2 → %60.8** çıktı. Karışma azaldı, hesap maliyeti neredeyse sıfır.

---

## 1. Neden boy?

Faz 1'den beri kimlik kararı **görünüşe** dayanıyor: OSNet parmak izi (%50), üst beden rengi (%20), alt beden rengi (%30). Görünüşün zayıf kaldığı yer, **benzer giyinmiş insanlar**. EPFL videosunda 4 kişiden 3'ü aynı renklerde giyinmişti.

Boy, kıyafetten bağımsız bir bilgi. Kişi ceketini çıkarsa da değişmez ve kameradan kameraya taşınır. Fikir stajyerden geldi: "Puan hesabına boy da eklenemez mi?"

**Zorluk:** Ekrandaki boy, gerçek boy değil. Kameraya yakın biri 400 piksel, uzaktaki aynı kişi 150 piksel görünür. Gerçek boyu bulmak için kameranın **kalibrasyonu** gerekir: lens bilgisi (K), kameranın açısı (R) ve konumu (t).

## 2. Boy nasıl hesaplanıyor? (`src/utils/height.py`)

Kamera matrisi `P = K [R | t]`, birimi santimetre:

1. **Ayak yerde.** Kutunun alt ortası zemindedir (z = 0). Zemin dönüşümü `H = P[:, (0,1,3)]` ile ayak noktası zemindeki (X, Y) konumuna geri çevrilir.
2. **Baş, ayağın tam üstünde.** Kutunun üst kenarının görüntüdeki satırı (v), bilinmeyen tek değer olan Z için bir doğrusal denklem verir:

```python
# height_at: v = (P1·[X Y Z 1]) / (P2·[X Y Z 1])  ->  Z için çözülür
a1 = P[1,0]*X + P[1,1]*Y + P[1,3]
a2 = P[2,0]*X + P[2,1]*Y + P[2,3]
Z  = (v_top*a2 - a1) / (P[1,2] - v_top*P[2,2])
```

Çıkan değer kutunun boyudur; saç da dahil olduğu için gerçek boydan biraz fazladır. Karşılaştırma hep aynı şekilde yapıldığı için bu fark sorun değil.

**Doğrulama:**
- WILDTRACK'in etiket kutuları 180 cm'lik sabit bir silindirden çizilmiş. Formül bu kutulardan **180.6–182.1 cm** buluyor.
- Kameraların yerden yüksekliği 2–3 m çıkıyor, ki bu doğru.
- Sentetik bir kamerada 160, 175 ve 190 cm'lik kişiler 1 cm'den az hatayla bulunuyor (`tests/test_faz5_height.py`).

## 3. Önce ölçtük: boy ne kadar işe yarıyor? (`tools/eval_height.py`)

**Ölçüm kurulumu:**
- Veri: WILDTRACK, C1, C2 ve C6 kameraları, 200 kare.
- Dedektör 7.158 kutu buldu. Kimlik etiketi temiz olsun diye bir kutu ancak etiketli kişiyle örtüşüyorsa **ve** ayağı kişinin etiketli zemin konumuna yakınsa eşleştirildi.
- Boyu güvenilir ölçülemeyen kutular dışarıda bırakıldı:

| Atılan kutular | Sayı |
|---|---|
| Kenarda kesik | 615 |
| Başkasıyla üst üste | 1.430 |

- Geriye **2.964 kutu, 172 kişi** kaldı.

**Ölçüm kalitesi:**

| | Değer |
|---|---|
| Ortanca boy (kamera başına) | C1 178, C2 174, C6 176 cm |
| Tek kutunun hatası (tipik / %90) | 2.0 / 8.8 cm |
| Aynı kişi, iki kamera arasındaki fark (tipik / %90) | 4.3 / 11.6 cm |
| Kişiler arası boy farkı (standart sapma) | 8.3 cm |

**Kamera farkı:** C1 herkesi ~2 cm uzun, C2 ~2 cm kısa ölçüyor. Sebep, kalibrasyondaki küçük hatalar. Bunu **etiket kullanmadan** düzelttik: her kameranın tüm ölçümlerinin ortancası genel ortancaya kaydırılıyor. Düzeltmeden sonra aynı kişinin iki kamera arasındaki farkı 4.3 cm'den **2.9 cm**'ye indi.

**Ayırt edicilik (AUC: 1.0 mükemmel, 0.5 yazı-tura):** 169 "aynı kişi, farklı kamera" çifti ile 37.232 "farklı kişi" çifti karşılaştırıldı.

| İpucu | AUC |
|---|---|
| Sistemin görünüş puanı (OSNet + renk) | 0.822 |
| Boy tek başına | 0.693; kamera düzeltmesiyle 0.742 |

Boy tek başına yetmez: insan boyları birbirine yakın. Ama ayırt ediciliği, Faz 1'deki üst beden rengi (0.70–0.72) kadar.

### İlk fikir işe yaramadı: "yasak kuralı"
İlk düşüncemiz şuydu: "Boy farkı X cm'den fazlaysa aynı kişi olamaz." Ölçüm bunun zayıf olduğunu gösterdi:

| X | Kaybedilen doğru eşleşme | Engellenen yanlış çift | Görünüşü en benzer yanlış çiftlerden yakalanan |
|---|---|---|---|
| 15 cm | %8.3 | %24 | %12 |
| 20 cm | %3.6 | %11 | **%5** |
| 25 cm | %3.6 | %4.5 | %1 |

Görünüşü birbirine en çok benzeyen insanlar genelde boyca da yakın. Yasak kuralı ya onları kaçırıyor ya da doğru eşleşmeleri bozuyor.

### İşe yarayan: küçük puan cezası
- 5 cm'ye kadar fark ölçüm gürültüsü sayılıyor.
- Bunun üstündeki her cm için birleşik puandan **0.003** düşülüyor. Örneğin 20 cm fark −0.045 puan demek.

Aynı güvenlik seviyesinde (farklı kişi çiftlerinin %1'i yanlışlıkla kabul edilirken) doğru tanıma oranı:

| Durum | Sadece görünüş | Görünüş + boy |
|---|---|---|
| Kişi bir süre izlendikten sonra | %19.5 | **%24.3–24.9** |
| İlk karar (3 kare, ~1.5 sn) | %13.6 | **%17.8–19.5** |
| AUC | 0.822 | **0.833–0.841** |

## 4. Sisteme nasıl eklendi?

| Dosya | Değişiklik |
|---|---|
| `src/utils/height.py` | Boy hesabı ve `HeightModel`: hangi kutu ölçülür, kamera farkı düzeltmesi, kişinin boyu (ortanca), puan cezası |
| `src/utils/config.py` | `HEIGHT_*` ayarları; kamera dosyasından `calibration:` okunuyor (`CAMERA_PROJECTIONS`) |
| `src/core/camera_node.py` | Görünüşü hesaplanan her kişinin boyu da ölçülüyor; ölçüm kimlik kararına, kayıt tamponuna ve kişi galerisine gidiyor |
| `src/tracking/person_manager.py` | Kişi başına son 60 boy ölçümü; birleştirmede listeler de birleşiyor |
| `src/tracking/identity_matcher.py` | Her adayın birleşik puanından boy cezası düşülüyor; log'da "height gap 12cm" görünüyor |
| `src/tracking/consolidator.py` | Kimlik toparlamada da aynı ceza (iki tarafta en az 3 ölçüm varsa) |
| `tools/eval_wildtrack.py` | WILDTRACK kalibrasyonu sisteme veriliyor |
| `tools/eval_height.py` | Bölüm 3'teki ölçüm aracı |
| `tests/test_faz5_height.py` | 5 yeni test |

**Hangi kutunun boyu ölçülüyor?**
- Kamera kalibre edilmiş olmalı.
- Kutu çerçeve kenarına değmemeli.
- Kişi başkasıyla üst üste olmamalı.
- Kutu en az 60 piksel yüksek olmalı.
- Boy/en oranı en az 1.8 olmalı (ayakta). **Oturan veya eğilen kişi ölçülmüyor**; ofis için önemli.
- Sonuç 140–220 cm arasında olmalı.

Bunlardan biri sağlanmazsa o karede boy kullanılmıyor ve sistem eskisi gibi sadece görünüşle karar veriyor.

**Kalibrasyonu olmayan kameralarda** (EPFL dahil) hiçbir şey değişmiyor; özellik kendiliğinden devre dışı kalıyor.

**Kapatmak için:** `HEIGHT_CUE_ENABLED = False`.

## 5. Sonuç: uçtan uca WILDTRACK testi, önce/sonra

Aynı veri (C1, C2, C6 × 200 kare), aynı ayarlar. Tek fark boy ipucunun kapalı ya da açık olması.

| Ölçüt | Boy kapalı | Boy açık | Değişim |
|---|---|---|---|
| **IDP global** (numara verildiğinde doğru mu?) | %55.2 | **%60.8** | +5.6 puan |
| IDF1 global | %7.3 | **%8.0** | +0.7 |
| IDR global | %3.9 | **%4.3** | +0.4 |
| IDP kamera içi | %64.3 | **%66.3** | +2.0 |
| Karışma (bir numaraya düşen kişi) | 1.97 | **1.83** | daha az |
| Parçalanma (bir kişiye düşen numara) | 1.24 | **1.19** | daha az |
| Numara takası (ID switch) | 1 | **0** | |
| Görsel korumanın geri aldığı numara | 7 | **4** | |
| Oluşturulan kimlik | 39 | 44 | +5 |
| Bulunan kişi / numara alan | %20.6 / %34.2 | %20.6 / %34.1 | aynı |

Kamera bazında IDP:

| Kamera | Kapalı | Açık |
|---|---|---|
| C1 | %84.9 | **%90.4** |
| C2 | %38.8 | **%41.4** |
| C6 | %89.6 | **%93.7** |

Kamera bazında IDF1: C1 9.0 → 8.0, C2 7.7 → 8.7, C6 8.8 → 9.4.

"Boy kapalı" sonucu, Faz 3'teki başlangıç ölçümüyle birebir aynı çıktı. Yani ölçüm tekrarlanabilir ve yeni kod, kapalıyken hiçbir şeyi değiştirmiyor.

**Nasıl okunmalı?**
- Asıl kazanç **kesinlikte**: sistem bir numara verdiğinde daha sık doğru, numaralar daha az karışıyor. Bu, rota raporunun güvenilirliği demek.
- Bedeli biraz daha fazla yeni kimlik (39 → 44). Bu, Faz 2'deki bilinçli tercihle aynı yönde: bölünmüş ama doğru rota, karışmış rotadan iyidir.
- IDF1 hâlâ düşük. Sebep değişmedi: dedektör kalabalık meydanda kişilerin sadece %21'ini buluyor. Boy bu darboğaza dokunmuyor.
- **Hız:** boy hesabı kutu başına 0.01 ms, karşılaştırma çift başına 0.02 ms, yani ölçülemeyecek kadar küçük. Bu koşudaki toplam süre farkı (222 → 433 sn) bilgisayarın o anki yükünden kaynaklandı: yavaşlık ilk kareden itibaren her karede aynı oranda. Aynı kod daha önce 326 sn de sürmüştü.

## 6. Dürüst uyarılar

1. **Ceza miktarı (0.003/cm) aynı sahnede seçildi.** Uçtan uca test de aynı sahnede. Kazanç iyimser olabilir. Ofis kayıtlarıyla yeniden ölçülmeli: `tools/eval_height.py` buna hazır.
2. **WILDTRACK'te herkes ayakta yürüyor.** Ofiste oturan, masa arkasında kalan insanlar olacak. Bunlar "ayakta değil" diye ölçülmüyor; ama bu kuralın ofiste ne kadar ölçüm bıraktığını gerçek görüntüyle görmek lazım.
3. **Ofis kameraları kalibre edilmeli.** WILDTRACK'in kalibrasyonu profesyonelce yapılmış. Bizde her kamera için bir kerelik bir işlem gerekecek: yere bilinen noktalar koyup tıklamak ve lens bilgisi. Basit bir kalibrasyon aracı sıradaki iş olabilir.
4. **Tek sahne, tek koşu.** Farklar küçük, ama hepsi aynı yönde: kesinlik, karışma, takas ve görsel koruma.

## 7. Kamera dosyasına kalibrasyon nasıl yazılır?

```yaml
cameras:
  - id: 0
    name: kapi
    source: rtsp://...
    calibration:            # santimetre; aşağıdaki sayılar sadece biçim örneği
      K: [[1743.4, 0, 934.5], [0, 1735.1, 444.4], [0, 0, 1]]
      rvec: [1.759, 0.467, -0.332]
      tvec: [-525.9, 45.4, 986.7]
```

Kalibrasyonu olmayan kamera eskisi gibi çalışır.

## 8. Komutlar

```powershell
# Boyun ayırt ediciliğini ölçmek (~3 dk)
.venv\Scripts\python.exe tools\eval_height.py --data D:\datasets\Wildtrack --cams 1,2,6 --frames 200
# Uçtan uca, boy açık (varsayılan) / kapalı
.venv\Scripts\python.exe tools\eval_wildtrack.py --data D:\datasets\Wildtrack --cams 1,2,6 --frames 200
.venv\Scripts\python.exe tools\eval_wildtrack.py --data D:\datasets\Wildtrack --cams 1,2,6 --frames 200 --set HEIGHT_CUE_ENABLED=False
# Testler
.venv\Scripts\python.exe tests\test_faz5_height.py
```
