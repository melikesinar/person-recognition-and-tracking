# Faz 6: Panele Soru-Cevap ("Soru sor" sekmesi)

## Özet

Panele **"💬 Soru sor"** sekmesi eklendi. Yönetici istatistikleri düz Türkçe sorabiliyor, örneğin "Mutfakta kaç kişi ne kadar durmuş?", "En çok hangi rota kullanılmış?" veya "Girişten mutfağa kaç kişi geçti?".

Temel ilke: **sayıları hiçbir zaman dil modeli hesaplamıyor.** Dil modelinin (Gemini) ya da kural tabanlı katmanın tek işi soruyu anlayıp hangi hesabın yapılacağını seçmek. Sayıları test edilmiş kendi kodumuz (`src/analytics/stats.py`) hesaplıyor. Her cevabın altında hangi hesabın yapıldığı ve sonuç tablosu görünüyor, yani yönetici sayıyı kendisi de kontrol edebiliyor.

| | Sadece kurallar | Gemini (önerilen) |
|---|---|---|
| Görülmemiş sorularda doğru | %81.5 | **%96.3** |
| Yanlış cevap (tehlikeli olan) | %16.7 | **%3.7** |
| Kapsam dışı soruyu reddetme | %72.7 | **%90.9** |
| Cevap süresi (medyan) | **0.06 sn** | 2.0 sn |
| Maliyet / internet | Ücretsiz, çevrimdışı | Ücretsiz kota, internet gerekir |
| Uydurulan sayı | 0 | 0 (54 soruda sayı denetimi hiç devreye girmedi) |

Ölçüm, sentetik demo ofis oturumunda ve kuralları ayarlarken **hiç kullanılmamış** 54 soruluk test setinde yapıldı. Ayrıntılar aşağıda.

---

## 1. Neden ve nasıl?

Projenin asıl çıktısı istatistikler: kim nerede ne kadar kaldı, hangi rotalar kullanıldı. Faz 4'teki panel bunları tablo ve grafiklerle gösteriyordu. Ama belirli bir soruya cevap aramak ("toplantı odasına insanlar nereden geliyor?") hâlâ sekmeler arasında dolaşmayı gerektiriyordu.

Dil modeli eklemenin en büyük riski **sayı uydurması**. LLM'e veriyi verip "hesapla" dersek bazen yanlış toplar ya da olmayan bir sayı söyler. İstatistik panelinde yanlış sayı, hiç cevap vermemekten daha kötü. Bu yüzden şu yapı kuruldu:

```
Soru ──► [Soru anlama]  ──► (hesap adı, argümanlar)  ──► [Bizim hesabımız]  ──► sayılar + tablo
          Gemini ya da                                    stats.py üstünde
          anahtar kelime kuralları                        11 sabit hesap
                                                                 │
          Gemini sayıları cümleye çevirir  ◄─────────────────────┘
          (sayı denetimi: cümledeki her sayı bizim sonucumuzda olmalı,
           yoksa cümle atılır ve hazır şablon metin gösterilir)
```

### 1.1 Hesaplar (`src/analytics/qa.py`)

| Hesap | Cevapladığı soru |
|---|---|
| `oturum_ozeti` | Genel durum: kaç kişi, kaç ziyaret, süre, en yoğun kamera |
| `kisi_sayisi` | Kaç farklı kişi (toplamda ya da bir kamera/alanda) |
| `kalis_suresi` | Bir yerde ne kadar kalınmış: ortalama, medyan, en uzun (kim), toplam, kişi sayısı |
| `en_yogun_yerler` | Yerlerin sıralaması: kişi, toplam süre ya da ortalama kalışa göre |
| `gecisler` | A'dan B'ye kaç kez, kaç kişi, aradaki süre; ya da A'dan sonra nereye gidiliyor |
| `en_cok_rotalar` | En çok kullanılan rotalar ve kaç kişi (yeni: `stats.route_counts`) |
| `rota_kullanimi` | "Giriş → Koridor → Mutfak" sırasıyla giden kişi sayısı |
| `yogunluk_zamani` | En kalabalık ve en sakin zaman dilimi |
| `giris_cikis` | Kapı sayacından giriş, çıkış ve fark |
| `simdi_gorunen` | Şu an (ya da kaydın sonunda) kim hangi kamerada |
| `kisi_rotasi` | Tek bir kişinin (P12) rotası |

Hepsi "son N dakika" filtresini destekliyor ve paneldeki "ziyaret arası" ile "en kısa ziyaret" ayarlarını kullanıyor. Böylece soru-cevap ile diğer sekmeler aynı sayıları gösteriyor.

Küçük ama önemli ayrıntılar:
- **Doğrudan geçiş yoksa:** "Girişten mutfağa kaç kişi geçti?" sorusunda arada Koridor olduğu için doğrudan geçiş sayısı 0. Bu durumda "doğrudan geçiş yok; önce Girişte, sonra Mutfakta görülen 35 kişi var" cevabı veriliyor.
- **Aynı alanı gören kameralar:** WILDTRACK ve EPFL'de kameralar aynı alanı görüyor. Oradaki "C1 → C6 → C1" gibi rotaların gerçek bir yürüyüş olmayabileceği cevaba not olarak ekleniyor.
- **Bilinmeyen yer:** "Banyoda ne kadar kalınmış?" sorusuna genel ortalama verilmiyor, "“banyo” diye bir yer bulamadım, yerler şunlar: …" deniyor.

### 1.2 Kural tabanlı soru anlama (`src/analytics/qa_rules.py`)

LLM kullanılmıyor: ücretsiz, anında (0.06 sn), internet gerektirmiyor. Türkçeye özel işlenenler:
- **Harf ve ek bağımsızlığı:** "Mutfak'ta", "mutfakta", "MUTFAKTA" aynı. ı/i, ş/s gibi harf farkları da önemsiz.
- **Ünsüz yumuşaması:** "Mutfak" → "mutfağa", "mutfağın" tanınıyor.
- **Yön ekleri:** "-dan/-den" nereden, "-a/-e" nereye demek. "Mutfağa koridordan" sorusu kelime sırası ters olsa da doğru okunuyor.
- **Zaman ifadeleri:** "son 30 dakika", "son yarım saat", "son 2 saatte".
- **Ad çakışmaları:** "Giriş" kamerasının adı, kapı sayacındaki "giriş" kelimesinden ayrılıyor. Bunun için yer adları anahtar kelime aramasından önce sorudan çıkarılıyor.
- **Kapsam dışı konular:** cinsiyet, yaş, kıyafet, isim, gelecek tahmini, başka günlerle karşılaştırma ve komutlar reddediliyor. Bu filtre **her modda** Gemini'den önce çalışıyor (bkz. 2.4).

### 1.3 Gemini bağlantısı (`src/analytics/qa_gemini.py`)

- **Ek paket yok:** Google'ın REST API'sine `requests` ile bağlanılıyor.
- **Function calling:** Gemini'ye 11 hesap, bu oturumdaki kamera, alan ve çizgi adlarıyla birlikte "araç" olarak tanıtılıyor. Yer adı yalnızca listeden seçilebiliyor, bu yüzden Gemini olmayan bir yer uyduramıyor.
- **İstek sayısı:** her soru için en fazla 2 istek gidiyor: biri hesabı seçmek, biri sonucu cümleye çevirmek.
- **Sayı denetimi:** Gemini'nin cümlesindeki her sayı, bizim sonucumuzda ya da soruda geçmek zorunda. Geçmeyen bir sayı varsa cümle atılıyor ve hazır şablon metin gösteriliyor.
- **Model:** varsayılan `gemini-flash-lite-latest` (ölçümde yaklaşık 2 sn). Bu model aşırı yoğun hatası (503) verirse `gemini-flash-latest` deneniyor. `gemini-3.5-flash` de doğru cevap verdi ama 20 sn sürdü.
- **Anahtar:** `GEMINI_API_KEY` ortam değişkeninden ya da git'e girmeyen `.env` dosyasından okunuyor. Anahtar koda yazılmıyor.

### 1.4 Modlar (`src/analytics/assistant.py`) ve panel

Panelin sol menüsünde "Soru-cevap modu" seçiliyor:

| Mod | Ne yapar |
|---|---|
| **Gemini** (varsayılan) | Her soruyu Gemini okur. İnternet, kota ya da yoğunluk sorunu olursa cevabı kurallar verir ve bu belirtilir |
| Sadece kurallar | Tamamen çevrimdışı ve ücretsiz |
| Önce kurallar, anlamazsa Gemini | En az Gemini isteğini kullanır. Ölçümde kurallardan pek iyi değil (bkz. 2.3) |

Sekmede ayrıca şunlar var:
- oturuma göre üretilen örnek soru düğmeleri
- soru geçmişi
- her cevabın kaynağı (⚙️ kural / ✨ Gemini) ve süresi
- "Nasıl hesaplandı?" kutusu: çağrılan hesap, argümanlar ve tablo

---

## 2. Ölçüm

### 2.1 Neden sentetik bir oturum?

Elimizdeki kayıtlarda (EPFL, WILDTRACK) kameralar aynı alanı görüyor. Bu yüzden gerçek rota ve geçiş yok, alan ve kapı sayacı da çok az. Soru-cevabı ölçebilmek için `tools/make_demo_session.py` ile **sentetik** bir ofis oturumu üretildi. Klasör adında ve panelde "sentetik" diye açıkça işaretli.

- 5 kamera: Giriş, Koridor, Mutfak, Toplantı, Çalışma Alanı. Kameralar aynı alanı görmüyor.
- Mutfakta iki alan var: kahve makinesi ve masa. Girişte bir kapı sayacı var.
- 09:00–11:20 arası 60 kişi, 7 farklı rota.
- Her kişinin gerçekte izlediği rota `truth.json` dosyasına yazılıyor.

**Sayıların doğruluğu:** hesapların verdiği değerler bu gerçek kayıtla karşılaştırıldı. Sonuçlar birebir aynı çıktı:
- 7 rotanın hepsinin kişi sayısı (14, 13, 8, …)
- kapıdan çıkan 33 kişi
- mutfağa giren 35 kişi

Yani doğru hesap seçildiğinde sayı da doğru. Bu yüzden aşağıdaki ölçüm "doğru hesap doğru argümanlarla seçildi mi?" sorusuna bakıyor.

### 2.2 İki soru seti (`tools/qa_questions.py`)

- **Ayar seti (60 soru):** kurallar bu sorulara bakılarak geliştirildi. Buradaki skor iyimserdir.
- **Test seti (54 soru):** kurallar bittikten **sonra**, onlara bakmadan yazıldı. İçinde devrik cümleler, soru işaretsiz sorular ve yeni tuzaklar var. Asıl skor budur.

Her iki sette de 9–11 **kapsam dışı** soru var, örneğin "Mutfakta kaç kadın vardı?", "Yarın kaç kişi gelir?", "Mehmet toplantıya katıldı mı?". Bunlarda doğru davranış sayı vermemek.

Sonuçlar üç türe ayrıldı:
- **Doğru:** doğru hesap ve doğru argümanlar seçildi, ya da kapsam dışı soru reddedildi.
- **Yanlış:** yanlış hesap seçildi ya da kapsam dışı soruya sayı verildi. Tehlikeli olan budur.
- **Anlamadı:** kapsam içindeki soruya "anlayamadım" denip örnek sorular gösterildi. Güvenli ama işe yaramaz.

Komut: `python tools/eval_qa.py --set test --mode all`

### 2.3 Sonuçlar

**Kural tabanlı katmanın gelişimi:**

| Sürüm | Ayar seti | Test seti |
|---|---|---|
| İlk sürüm | %78.3 (kapsam dışı reddetme %33) | — |
| Türkçe düzeltmeleri (ünsüz yumuşaması, ekler, kapsam dışı filtre) | %100 | **%83.3** |
| + Gerçek kayıtlarda bulunan sorunlar (çizgi adları, olmayan kamera) | %100 | **%81.5** |

Ayar setinde %100'e ulaşmak kolay; görülmemiş sorularda kurallar %81–83'te kalıyor. Gerçek kayıtlar için eklenen "X kamerası" kuralı test setinde yeni bir hata yaptı ("ortalama kalışı en uzun **olan kamera**" sorusunda "olan" kamera adı sanıldı). Bu hata ölçümden sonra düzeltildi, ama yukarıdaki %81.5 düzeltme öncesi değer. Test setine bakılarak yapılan düzeltme skoru şişireceği için yeniden ölçülmedi.

**Üç mod, test seti (54 görülmemiş soru):**

| | Kurallar | Gemini | Önce kurallar, sonra Gemini | Gemini + kapsam dışı filtre (son hali) |
|---|---|---|---|---|
| Doğru | %83.3 | %94.4 | %83.3 | **%96.3** |
| Yanlış | %14.8 | %5.6 | %16.7 | **%3.7** |
| Anlamadı | %1.9 | %0 | %0 | %0 |
| Kapsam içinde doğru | %86.0 | **%97.7** | %88.4 | **%97.7** |
| Kapsam dışını reddetme | %72.7 | %81.8 | %63.6 | **%90.9** |
| Süre (medyan / en uzun) | 0.06 / 0.17 sn | 2.0 / 3.2 sn | 0.1 / 2.7 sn | ~2 sn |
| Gemini'ye giden soru | 0 | 54 | 8 | ~48 |

(Bu tablodaki ilk üç sütun, kural katmanının ikinci sürümüyle aynı anda yapılan çalıştırmadan geliyor. Son sütun, kapsam dışı filtrenin Gemini sonuçlarına uygulanmasıyla yeni istek gönderilmeden hesaplandı. Filtre kapsam içindeki hiçbir soruyu engellemedi.)

**Çıkan dersler:**
1. **Gemini soruyu anlamada açıkça daha iyi.** Kapsam içi sorularda %97.7 başarıya karşı kurallar %86. Kuralların kaçırdıkları devrik cümleler ("toplantı odasına insanlar nereden geliyor" sorusunu kalış süresi sorusu sandı), yazıyla sayılar ("iki rota") ve "P23'ün" gibi ekli kişi numaralarıydı.
2. **"Önce kurallar" modu beklediğim gibi çalışmadı.** Kurallar neredeyse hiç "anlamadım" demiyor, yanlış da olsa bir cevap üretiyor. Bu yüzden Gemini'ye sadece 8 soru gitti ve doğruluk kurallarla aynı kaldı. Bu nedenle varsayılan mod **Gemini** yapıldı; kurallar yedek olarak kaldı.
3. **Gemini de kapsam dışı sorulara bazen sayı veriyor.** Örneğin "yarın mutfak kalabalık olur mu?" sorusuna bugünün yoğunluk saatini verdi. Kural katmanının kapsam dışı filtresi her modda Gemini'den önce çalıştırılarak bu kapatıldı (%81.8 → %90.9).
4. **Sayı uydurma:** 54 soruda Gemini'nin cümlesi sayı denetiminden bir kez bile düşmedi. Bir cevapta ise sonuçta olmayan bir ifade ekledi ("canlı olarak kaydedilmiştir"). Talimata "sonuçta olmayan bilgi ekleme" kuralı eklendi. Sayı denetimi bu tür sözel eklemeleri yakalayamıyor; bu bir sınır.

**Kalan hatalar (Gemini, son hali):**
- "toplam süre olarak en yoğun yer": Gemini kameralar yerine alanları sıraladı. Soru iki şekilde de okunabilir.
- "en az kişi hangi kamerada görüldü": sıralama şimdilik sadece "en çok" yönünde. "En az" desteği eklenmeli.

---

## 3. Gizlilik ve maliyet

- **Google'a giden veri:** soru, oturumdaki kamera, alan ve çizgi adları, hesabın sonucu (sayılar, süreler, "P12" gibi anonim numaralar). **Görüntü, yüz ya da isim gitmez.**
- **Ücretsiz kullanım şartı:** Google'ın şartlarına göre ücretsiz kullanımda gönderilen içerik Google ürünlerini geliştirmek için kullanılabilir. Gerçek ofis verisiyle kullanmadan önce şirketin onayı alınmalı. Onay çıkmazsa "Sadece kurallar" modu tamamen çevrimdışı çalışıyor.
- **Ölçümün maliyeti:** 54 soruluk ölçüm yaklaşık 110 istek kullandı. Bu, ücretsiz kotanın küçük bir kısmı. İstekler arasında 4 sn beklendi.
- **Hata durumları:** internet yoksa, kota dolarsa ya da model yoğunsa kullanıcıya bildiriliyor ve kural cevabı gösteriliyor. Panel kilitlenmiyor.

---

## 4. Sınırlar (dürüst değerlendirme)

1. **Sentetik veri:** soru-cevap gerçek bir ofis kaydında henüz ölçülmedi. Sorular da benim yazdığım sorular; gerçek kullanıcıların soruları farklı olabilir. Ofis kaydı gelince birkaç kişiye soru yazdırıp yeniden ölçmek gerekir.
2. **Cevap, verinin doğruluğundan iyi olamaz:** gerçek sistemde kimlik kesinliği yaklaşık %61 (Faz 5, WILDTRACK). "Kaç farklı kişi" gibi sorularda kimlik bölünmesi yüzünden sayı gerçekten yüksek çıkabilir. Soru-cevap bu hatayı düzeltmez, sadece doğru hesabı seçer.
3. **Tek oturum:** "dünle karşılaştır" ya da "geçen hafta" soruları desteklenmiyor. Bunun için birden fazla oturumu birleştiren bir hesap gerekir.
4. **"En az" sıralaması** ve **alanlar arası rota** henüz yok.
5. **Gemini'nin cümlesi:** sayı denetimi sayıları korur, ama küçük sözel eklemeleri yakalamaz.

---

## 5. Dosyalar

| Dosya | Ne |
|---|---|
| `src/analytics/qa.py` | 11 hesap, yer adı eşleştirme (ekler, ünsüz yumuşaması), cevap metinleri |
| `src/analytics/qa_rules.py` | Kural tabanlı soru anlama, kapsam dışı filtre |
| `src/analytics/qa_gemini.py` | Gemini REST bağlantısı, function calling, sayı denetimi, yedek model |
| `src/analytics/assistant.py` | Modlar ve hata durumunda kurala dönüş |
| `src/analytics/stats.py` | Yeni: `route_counts` (rota başına kişi sayısı) |
| `dashboard/app.py` | "💬 Soru sor" sekmesi, mod seçimi |
| `tools/make_demo_session.py` | Sentetik ofis oturumu + gerçek rotalar (`truth.json`) |
| `tools/qa_questions.py` | Ayar seti (60) + test seti (54) |
| `tools/eval_qa.py` | Ölçüm aracı |
| `tests/test_faz6_qa.py` | 5 test: bilinen sayılar, Türkçe ekler, kurallar, sayı denetimi (sahte Gemini ile), modlar |

## 6. Komutlar

```bash
# Sentetik demo oturumu (bir kez)
.venv\Scripts\python.exe tools\make_demo_session.py

# Panel → "💬 Soru sor" sekmesi
.venv\Scripts\streamlit.exe run dashboard\app.py

# Ölçüm: sadece kurallar (anahtar gerekmez) / üç mod (GEMINI_API_KEY gerekir, ~6 dk)
.venv\Scripts\python.exe tools\eval_qa.py --set test
.venv\Scripts\python.exe tools\eval_qa.py --set test --mode all

# Testler
.venv\Scripts\python.exe tests\test_faz6_qa.py
```

Gemini anahtarı: https://aistudio.google.com adresinden alınır, proje klasöründeki `.env` dosyasına `GEMINI_API_KEY=...` satırı olarak yazılır. `.env` git'e girmez.
