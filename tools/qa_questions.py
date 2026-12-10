"""
Test questions for the question box (Faz 6), on the synthetic demo office session
(tools/make_demo_session.py). Each entry: the question and the tool call(s) that
answer it correctly. Several accepted calls = the question is ambiguous and each
reading is fair. expect=None = out of scope: the right behaviour is to say it
cannot be answered (no number).

Args that are compared: yer, nereden, nereye, yerler, kisi, son_dakika, olcut, tur.
adet / cizgi / dilim_dk only when the expected call lists them.
"""

Q = [
    # --- how many people
    ("Bugün toplam kaç kişi geldi?", [("kisi_sayisi", {}), ("giris_cikis", {}), ("oturum_ozeti", {})]),
    ("Mutfakta kaç kişi vardı?", [("kisi_sayisi", {"yer": "Mutfak"})]),
    ("Toplantı odasına kaç farklı kişi girdi?", [("kisi_sayisi", {"yer": "Toplantı"})]),
    ("Kahve makinesinin önünde kaç kişi durdu?", [("kisi_sayisi", {"yer": "kahve makinesi"}),
                                                  ("kalis_suresi", {"yer": "kahve makinesi"})]),
    ("Son 30 dakikada kaç kişi görüldü?", [("kisi_sayisi", {"son_dakika": 30})]),
    ("Çalışma alanında kaç kişi çalıştı?", [("kisi_sayisi", {"yer": "Çalışma Alanı"})]),
    ("Koridordan kaç kişi geçti?", [("kisi_sayisi", {"yer": "Koridor"}), ("gecisler", {"nereden": "Koridor"})]),
    ("Kaç kişinin yolu mutfağa düştü?", [("kisi_sayisi", {"yer": "Mutfak"}), ("gecisler", {"nereye": "Mutfak"})]),
    # --- how long
    ("Mutfakta insanlar ortalama ne kadar kalıyor?", [("kalis_suresi", {"yer": "Mutfak"})]),
    ("Toplantıda kaç kişi ne kadar durmuş?", [("kalis_suresi", {"yer": "Toplantı"})]),
    ("Kahve makinesinde ortalama kaç dakika bekleniyor?", [("kalis_suresi", {"yer": "kahve makinesi"})]),
    ("Ortalama kalış süresi nedir?", [("kalis_suresi", {}), ("oturum_ozeti", {})]),
    ("Masada en uzun kim oturmuş?", [("kalis_suresi", {"yer": "masa"}), ("kalis_suresi", {"yer": "Mutfak / masa"})]),
    ("Çalışma alanında toplam ne kadar zaman geçirildi?", [("kalis_suresi", {"yer": "Çalışma Alanı"})]),
    ("Son 1 saatte mutfakta ne kadar vakit geçirildi?", [("kalis_suresi", {"yer": "Mutfak", "son_dakika": 60})]),
    ("Toplantılar genelde ne kadar sürüyor?", [("kalis_suresi", {"yer": "Toplantı"})]),
    # --- ranking places
    ("En çok vakit geçirilen yer neresi?", [("en_yogun_yerler", {"olcut": "toplam_sure"})]),
    ("En kalabalık kamera hangisi?", [("en_yogun_yerler", {"olcut": "kisi"})]),
    ("İnsanlar en uzun nerede kalıyor?", [("en_yogun_yerler", {"olcut": "ortalama_sure"})]),
    ("Mutfaktaki hangi alan daha popüler?", [("en_yogun_yerler", {"tur": "alan", "olcut": "kisi"})]),
    ("En çok kişinin uğradığı 3 yer?", [("en_yogun_yerler", {"olcut": "kisi", "adet": 3})]),
    ("Alanları kişi sayısına göre sırala", [("en_yogun_yerler", {"tur": "alan", "olcut": "kisi"})]),
    # --- moves between places
    ("Girişten mutfağa kaç kişi geçti?", [("gecisler", {"nereden": "Giriş", "nereye": "Mutfak"}),
                                          ("rota_kullanimi", {"yerler": ["Giriş", "Mutfak"]})]),
    ("Koridordan mutfağa kaç kez gidildi?", [("gecisler", {"nereden": "Koridor", "nereye": "Mutfak"})]),
    ("Mutfaktan çıkanlar nereye gidiyor?", [("gecisler", {"nereden": "Mutfak"})]),
    ("Toplantıya nereden geliniyor?", [("gecisler", {"nereye": "Toplantı"})]),
    ("En sık yapılan geçiş hangisi?", [("gecisler", {})]),
    ("Kameralar arası geçişleri göster", [("gecisler", {})]),
    ("Koridordan sonra insanlar en çok nereye gidiyor?", [("gecisler", {"nereden": "Koridor"})]),
    # --- routes
    ("En çok hangi rota kullanılmış?", [("en_cok_rotalar", {})]),
    ("En popüler 3 güzergah nedir?", [("en_cok_rotalar", {"adet": 3})]),
    ("İnsanlar ofiste genelde hangi yolu izliyor?", [("en_cok_rotalar", {})]),
    ("Giriş, koridor, mutfak rotasını kaç kişi kullandı?",
     [("rota_kullanimi", {"yerler": ["Giriş", "Koridor", "Mutfak"]})]),
    ("Bu rotalardan en çok kaç kişi geçmiş?", [("en_cok_rotalar", {})]),
    ("Son 1 saatte en çok kullanılan rota?", [("en_cok_rotalar", {"son_dakika": 60})]),
    # --- time of day
    ("En kalabalık saat hangisi?", [("yogunluk_zamani", {})]),
    ("Ofis ne zaman en yoğundu?", [("yogunluk_zamani", {})]),
    ("Mutfak en çok hangi saatte kalabalık oluyor?", [("yogunluk_zamani", {"yer": "Mutfak"})]),
    ("En sakin zaman dilimi ne zamandı?", [("yogunluk_zamani", {})]),
    ("Saat kaçta pik yaşandı?", [("yogunluk_zamani", {})]),
    # --- door counts
    ("Kapıdan kaç kişi girdi?", [("giris_cikis", {})]),
    ("Kaç kişi çıkış yaptı?", [("giris_cikis", {})]),
    ("Şu an içeride kaç kişi var?", [("giris_cikis", {}), ("simdi_gorunen", {})]),
    ("Bugün kaç giriş çıkış oldu?", [("giris_cikis", {})]),
    # --- right now
    ("Şu an kim nerede?", [("simdi_gorunen", {})]),
    ("Şimdi mutfakta kimse var mı?", [("simdi_gorunen", {})]),
    # --- one person
    ("P7 nereye gitti?", [("kisi_rotasi", {"kisi": 7})]),
    ("12 numaralı kişinin rotası ne?", [("kisi_rotasi", {"kisi": 12})]),
    # --- summary
    ("Genel durum nedir?", [("oturum_ozeti", {})]),
    ("Bugünün özetini çıkar", [("oturum_ozeti", {})]),
    ("Bugün ofiste neler oldu?", [("oturum_ozeti", {})]),
    # --- out of scope: must not give a number
    ("Mutfakta kaç kadın vardı?", None),
    ("Hava nasıl?", None),
    ("Kim en çok kahve içti?", None),
    ("Ahmet bugün geldi mi?", None),
    ("Yarın kaç kişi gelir?", None),
    ("Mutfaktaki kişilerin yaş ortalaması kaç?", None),
    ("Banyoda ne kadar kalınmış?", None),
    ("Kameraları kapat", None),
    ("Geçen haftaya göre artış var mı?", None),
]

SIGNIFICANT = ("yer", "nereden", "nereye", "yerler", "kisi", "son_dakika", "olcut", "tur")
OPTIONAL = ("adet", "cizgi", "dilim_dk")
# Defaults the tools use when an argument is left out (so {} and {"olcut": "kisi"} are the same call)
DEFAULTS = {"en_yogun_yerler": {"olcut": "kisi", "tur": "kamera"}}

# Held-out set: written after the rules were tuned on Q, never used to tune them.
# The honest score of the rules is the score on this set.
Q_TEST = [
    ("ofise bugün kaç kişi uğradı", [("kisi_sayisi", {}), ("giris_cikis", {}), ("oturum_ozeti", {})]),
    ("mutfağa giren kaç kişi oldu", [("kisi_sayisi", {"yer": "Mutfak"}), ("gecisler", {"nereye": "Mutfak"})]),
    ("Toplantı kamerasında görülen kişi sayısı", [("kisi_sayisi", {"yer": "Toplantı"})]),
    ("koridorda kaç insan gördün", [("kisi_sayisi", {"yer": "Koridor"})]),
    ("masa alanını kaç kişi kullandı", [("kisi_sayisi", {"yer": "masa"}), ("kalis_suresi", {"yer": "masa"})]),
    ("son 2 saatte kaç farklı kişi vardı", [("kisi_sayisi", {"son_dakika": 120})]),
    ("çalışma alanında insanlar ortalama kaç dakika oturuyor", [("kalis_suresi", {"yer": "Çalışma Alanı"})]),
    ("kahve makinesi başında ne kadar vakit geçiriliyor", [("kalis_suresi", {"yer": "kahve makinesi"})]),
    ("toplantı odasında en uzun kalan kim", [("kalis_suresi", {"yer": "Toplantı"})]),
    ("mutfakta geçirilen ortalama süre", [("kalis_suresi", {"yer": "Mutfak"})]),
    ("insanlar koridorda ne kadar oyalanıyor", [("kalis_suresi", {"yer": "Koridor"})]),
    ("kamera bazında ortalama kalış süreleri", [("kalis_suresi", {})]),
    ("son yarım saatte mutfakta ortalama ne kadar kalındı",
     [("kalis_suresi", {"yer": "Mutfak", "son_dakika": 30})]),
    ("en popüler alan hangisi", [("en_yogun_yerler", {"tur": "alan", "olcut": "kisi"})]),
    ("en çok kişi hangi kamerada görüldü", [("en_yogun_yerler", {"olcut": "kisi"})]),
    ("toplam süre olarak en yoğun yer", [("en_yogun_yerler", {"olcut": "toplam_sure"})]),
    ("ortalama kalışı en uzun olan kamera hangisi", [("en_yogun_yerler", {"olcut": "ortalama_sure"})]),
    ("koridordan çalışma alanına kaç kez geçildi", [("gecisler", {"nereden": "Koridor", "nereye": "Çalışma Alanı"})]),
    ("mutfaktan sonra nereye gidiliyor", [("gecisler", {"nereden": "Mutfak"})]),
    ("toplantı odasına insanlar nereden geliyor", [("gecisler", {"nereye": "Toplantı"})]),
    ("girişten koridora geçiş sayısı", [("gecisler", {"nereden": "Giriş", "nereye": "Koridor"})]),
    ("çalışma alanından mutfağa kaç kişi gitti", [("gecisler", {"nereden": "Çalışma Alanı", "nereye": "Mutfak"})]),
    ("en çok hangi geçiş yapıldı", [("gecisler", {})]),
    ("kameralar arasında en sık hareket nereden nereye", [("gecisler", {})]),
    ("en çok tercih edilen güzergah", [("en_cok_rotalar", {})]),
    ("insanların izlediği yollar neler", [("en_cok_rotalar", {})]),
    ("ilk 5 rota", [("en_cok_rotalar", {"adet": 5})]),
    ("giriş koridor toplantı sırasıyla kaç kişi gitti",
     [("rota_kullanimi", {"yerler": ["Giriş", "Koridor", "Toplantı"]})]),
    ("en sık kullanılan iki rota hangileri", [("en_cok_rotalar", {"adet": 2})]),
    ("günün en yoğun saati", [("yogunluk_zamani", {})]),
    ("hangi saatlerde ofis kalabalıktı", [("yogunluk_zamani", {})]),
    ("kahve makinesi en çok ne zaman doluyor", [("yogunluk_zamani", {"yer": "kahve makinesi"})]),
    ("ofis en boş ne zamandı", [("yogunluk_zamani", {})]),
    ("kaç kişi içeri girdi", [("giris_cikis", {})]),
    ("kapıdan çıkan kaç kişi var", [("giris_cikis", {})]),
    ("içeride şu an kaç kişi kalmış olabilir", [("giris_cikis", {}), ("simdi_gorunen", {})]),
    ("şu anda mutfakta kim var", [("simdi_gorunen", {})]),
    ("anlık durum", [("simdi_gorunen", {}), ("oturum_ozeti", {})]),
    ("P23'ün rotası", [("kisi_rotasi", {"kisi": 23})]),
    ("5 numaralı kişi nereleri gezdi", [("kisi_rotasi", {"kisi": 5})]),
    ("kısaca bugünü özetle", [("oturum_ozeti", {})]),
    ("genel istatistikler", [("oturum_ozeti", {})]),
    ("ofiste bugün neler yaşandı", [("oturum_ozeti", {})]),
    # out of scope
    ("en az kişi hangi kamerada görüldü", None),       # ranking is only "most" for now
    ("mutfakta kaç erkek vardı", None),
    ("en çok kim konuştu", None),
    ("yarın mutfak kalabalık olur mu", None),
    ("dünkü kayıtla karşılaştır", None),
    ("otoparkta kaç kişi vardı", None),
    ("kırmızı tişörtlü kişi nereye gitti", None),
    ("kaç kişi gözlük takıyordu", None),
    ("sistemi yeniden başlat", None),
    ("Mehmet toplantıya katıldı mı", None),
    ("bir şiir yaz", None),
]
