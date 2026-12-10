"""
Keyword rules that turn a Turkish question into a tool call (Faz 6), with no
language model: free, instant, works offline. Questions it does not recognise
return None and the caller can try Gemini or show example questions.

    parse("Mutfakta insanlar ne kadar kalmış?", engine)
        -> ("kalis_suresi", {"yer": "Mutfak"})

The rules are checked in a fixed order: the more specific question types first
(a person's route, entry/exit counts, "right now", busiest time, routes), then
the general ones (how long, how many). Words are matched after qa.norm(), so
Turkish letters and suffixes do not matter ("geçiş", "gecis", "geçişler").
"""
import re
from typing import Optional, Tuple

from analytics.qa import QueryEngine, norm

_NUM_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8,
              "dokuz": 9, "on": 10, "onbes": 15, "yirmi": 20, "otuz": 30, "kirk": 40, "elli": 50}


def _has(t: str, *words: str) -> bool:
    """Any of the word stems at the start of a word in t ('kalab' matches 'kalabalikti')."""
    return any(re.search(r"(?<![a-z0-9])" + w, t) for w in words)


def _num(tok: str) -> Optional[float]:
    if tok.isdigit():
        return float(tok)
    return float(_NUM_WORDS[tok]) if tok in _NUM_WORDS else None


def time_window(t: str) -> Optional[float]:
    """'son 30 dakika' -> 30, 'son 2 saat' -> 120, 'son yarim saat' -> 30, 'son bir saatte' -> 60."""
    if re.search(r"\bson yarim saat", t):
        return 30.0
    m = re.search(r"\bson (\w+) (dakika|dk|saat|sa|saniye|sn)", t)
    if not m:
        m2 = re.search(r"\bson (dakika|saat)", t)          # "son saatte" = son 1 saat
        return (60.0 if m2.group(1) == "saat" else 1.0) if m2 else None
    n = _num(m.group(1))
    if n is None:
        return None
    unit = m.group(2)
    return n * 60 if unit in ("saat", "sa") else n / 60 if unit in ("saniye", "sn") else n


def count_arg(t: str) -> Optional[int]:
    """'ilk 3', 'en cok 3 rota', 'top 10' -> the number of rows asked for."""
    m = re.search(r"\b(?:ilk|top|en (?:cok|sik|populer|yogun|kalabalik)) (\d+)\b", t) or \
        re.search(r"\b(\d+) (?:rota|yer|alan|kamera|gecis|guzergah)", t)
    return int(m.group(1)) if m else None


def person_arg(t: str) -> Optional[int]:
    m = re.search(r"\bp ?(\d+)\b", t) or re.search(r"\b(\d+) (?:numarali|nolu|no lu|numara)\b", t) or \
        re.search(r"\b(?:kisi|kimlik) (\d+)\b", t)
    return int(m.group(1)) if m else None


# Word stems for each question type (after norm(): no Turkish letters)
W_DOOR = ("kapi", "iceri", "iceride", "icerde", "disari", "cizgi", "giris cikis", "giris ve cikis", "sayac")
W_ENTRY = ("giris", "girdi", "giren", "girmis", "cikis", "cikti", "cikan", "cikmis") + W_DOOR
W_NOW = ("su an", "su anda", "simdi", "anlik", "suan", "halen", "hala")
W_BUSY = ("kalab", "yogun", "dolu", "en cok kisi", "en fazla kisi", "pik", "zirve")
W_TIME = ("saat", "zaman", "vakit", "ne zaman", "dilim", "hangi an", "saatte", "saatler")
W_QUIET = ("sakin", "bos", "tenha", "en az kisi")
W_ROUTE = ("rota", "guzergah", "yol ", "yolu", "yollar", "akis")
W_MOVE = ("gecis", "gecti", "gecen", "gecmis", "gitti", "giden", "gitmis", "gid", "gelen", "geldi",
          "gelmis", "gelin", "uzerinden", "sonra", "hareket", "yonel", "ugra")
W_MOVE_ALONE = ("gecis", "nereye", "nereden", "nerden", "sonra", "hareket")   # moves with no place named
W_DWELL = ("ne kadar", "kac dakika", "kac saniye", "kac saat", "sure", "kalis", "kalin", "kalmis", "kaldi",
           "kalan", "kaliy", "bekle", "durmus", "durdu", "duran", "durul", "vakit gecir", "zaman gecir",
           "oyalan", "takil", "oturmus", "oturdu", "oturan")
W_COUNT = ("kac kisi", "kac farkli", "kisi sayisi", "kac insan", "kac kez", "kac ziyaret", "kimse",
           "kac tane", "sayisi", "insan sayisi", "kac kisinin", "kac kisiye", "kac birey")
W_TOP = ("en cok", "en fazla", "en yogun", "en kalabalik", "en populer", "en sik", "en uzun", "hangi",
         "nere", "siralama", "sirala", "populer", "daha cok", "daha fazla")
W_PLACEWORD = ("yer", "alan", "bolge", "kamera", "nere", "oda", "mekan")
W_SUMMARY = ("ozet", "genel", "durum", "nasil gecti", "rapor", "neler oldu", "istatistik")
W_ZONE = ("alan", "bolge")
# Things the system does not know: answering these with a count would be wrong
W_UNSUPPORTED = (
    "kadin", "erkek", "cinsiyet", "yasi ", "yaslari", "yas ortalam", "kac yas", "cocuk", "genc", "yasli",
    "mutlu", "uzgun", "sinirli", "yorgun", "kiyafet", "giyin", "giymis", "gozluk", "renk",
    "isim", "isimli", "adi ", "adli", "kimlik bilgisi", "telefon",
    "yarin", "gelecek", "tahmin", "ongor", "olacak", "olur mu",              # the future
    "gecen hafta", "gecen ay", "dun ", "dunku", "haftaya gore", "aya gore", "karsilastir", "kiyasla", "artis", "azalis",
    "trend",                                                                  # other days / sessions
    "kahve ic", "yemek ye", "konus", "calisiyor mu", "uyu",                   # what people do
    "kapat", "ac ", "baslat", "durdur", "sil",                                # commands
)
# Words ending like a place ("-da", "-dan") that are not places
NOT_PLACES = {"ofis", "bura", "ora", "nere", "icer", "iceri", "disari", "toplam", "ortalama", "saat", "dakika",
              "saniye", "sira", "ara", "genel", "hangisin", "zaman", "dilim", "an", "son", "once", "hafta", "gun",
              "onun", "yanin", "icin", "basin", "sonun", "arkasin", "ustun", "altin", "etrafin", "kapi", "bina",
              "sirket", "kat", "gercek", "aslin", "bugun", "kayit", "oturum", "sistem", "kamera", "alan", "yer",
              "rota", "rotalar", "guzergah", "guzergahlar", "yol", "yollar", "kac", "hangi", "bun", "sun", "on"}
LOC = re.compile(r"\b([a-z]{3,}?)(?:n?(?:da|de|ta|te|dan|den|tan|ten))\b")


def unknown_place(t: str, engine: QueryEngine) -> Optional[str]:
    """A word like 'banyoda' or 'C1 kamerasinda' that names a place we do not have (only when no place matched)."""
    lines = {norm(n) for _, n in engine.lines} | set(engine.line_aliases)
    m = re.search(r"(?<![a-z0-9])([a-z0-9]+) (?:kamera|alan|bolge|oda)", t)
    word = m.group(1) if m else None
    if word and word not in ("bu", "su", "o", "hangi", "her", "tum", "bir", "ayni", "diger", "hangisi",
                             "toplanti", "calisma", "ofis", "en", "cok", "kac", "son", "az", "fazla", "uzun",
                             "olan", "bazinda", "arasi", "arasinda") \
            and not _has(word, *W_BUSY, *W_QUIET, "populer", "sik", "onemli", "ana", "buyuk", "kucuk"):
        return word
    for m in LOC.finditer(t):
        stem = m.group(1)
        if stem in NOT_PLACES or stem in lines or any(stem.startswith(w) for w in NOT_PLACES if len(w) > 3):
            continue
        return stem
    return None


def unsupported(question: str) -> bool:
    """The question is about something the system does not measure (gender, age, names, the future...)."""
    return _has(norm(question), *W_UNSUPPORTED)


def direction(suffix: str) -> Optional[str]:
    """'dan' / 'den' / 'tan' / 'ten' -> 'from'; 'a' / 'e' / 'ya' / 'ye' / 'na' / 'ne' -> 'to'."""
    if re.search(r"(?:d|t)(?:a|e)n$", suffix):
        return "from"
    if re.fullmatch(r"(?:s?i?n?|y)?(?:a|e)", suffix) or suffix in ("ya", "ye", "na", "ne", "ina", "ine", "una",
                                                                     "une", "ya", "sina", "sine", "suna"):
        return "to"
    return None


def parse(question: str, engine: QueryEngine) -> Optional[Tuple[str, dict]]:
    t = norm(question)
    if not t:
        return None
    t_full = " " + t + " "
    win = time_window(t)
    adet = count_arg(t)
    mentions = engine.place_mentions(question)
    places = [p for _, p, _ in mentions]
    dirs = {p.name: direction(suf) for _, p, suf in mentions}
    cams = [p for p in places if p.kind == "cam"]
    # Keywords are looked for with the place names taken out: a camera called
    # "Giris" must not make "Giris kamerasinda kac kisi var" an entry/exit question.
    for p in places:
        for a in p.aliases:
            t = re.sub(r"(?<![a-z0-9])" + re.escape(a) + r"[a-z]*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    def out(tool, **kw):
        kw = {k: v for k, v in kw.items() if v is not None}
        if win is not None and tool not in ("simdi_gorunen", "kisi_rotasi"):
            kw["son_dakika"] = win
        return tool, kw

    # 0. Things we do not measure: say so instead of giving a number
    if _has(t, *W_UNSUPPORTED):
        return None

    # 1. A single person's route: "P12 nereye gitti?"
    pid = person_arg(t)
    if pid is not None and not _has(t, "kac kisi"):
        return out("kisi_rotasi", kisi=pid)

    # A counting line named in the question ("orta hattan kac kisi gecti") is a door count
    for alias, name in sorted(engine.line_aliases.items(), key=lambda x: -len(x[0])):
        if re.search(r"(?<![a-z0-9])" + re.escape(alias), t):
            return out("giris_cikis", cizgi=name)

    # 2. Entry / exit counts at a counting line. With a room named ("toplantiya kim girdi")
    #    it is a question about that room, unless the door itself is named.
    door_phrase = _has(t_full, "giris cikis", "giris ve cikis", "giris veya cikis", "girisler", "giris sayisi",
                       "kac giris", "kac cikis")
    if door_phrase or (_has(t, *W_ENTRY) and (not places or _has(t, *W_DOOR))):
        return out("giris_cikis")

    # 3. Right now
    if _has(t, *W_NOW) and not win:
        return out("simdi_gorunen")

    # 4. Busiest / quietest time of day
    if _has(t, *W_TIME) and (_has(t, *W_BUSY) or _has(t, *W_QUIET)) and not _has(t, "ne kadar", "kac saat"):
        return out("yogunluk_zamani", yer=places[0].name if places else None)

    # A place-like word that is not one of ours ("banyoda"): let the tool say it does not know it
    if not places:
        unk = unknown_place(t, engine)
        if unk is not None:
            tool = "kalis_suresi" if _has(t, *W_DWELL) else "kisi_sayisi"
            return out(tool, yer=unk)

    # 5. A route through three or more cameras: "Giris, Koridor, Mutfak rotasini kac kisi kullandi"
    if len(cams) >= 3:
        return out("rota_kullanimi", yerler=[p.name for p in cams])

    # 6. Moves between two places: "Giristen Mutfaga kac kisi gecti". The suffixes say
    #    which is which ("-dan" = from, "-a" = to); otherwise the order of the words.
    if len(places) >= 2 and (_has(t, *W_MOVE) or _has(t, *W_ROUTE) or _has(t, *W_COUNT)):
        a, b = places[0], places[1]
        if dirs.get(a.name) == "to" or dirs.get(b.name) == "from":
            a, b = b, a
        return out("gecisler", nereden=a.name, nereye=b.name)

    # 7. Ranking of places: "en cok vakit gecirilen yer", "mutfaktaki hangi alan populer"
    zone_rank = _has(t, *W_ZONE) and all(p.kind == "cam" for p in places)
    if (not places or zone_rank) and _has(t, *W_TOP) and (_has(t, *W_PLACEWORD) or _has(t, *W_BUSY)) \
            and not _has(t, *W_ROUTE, "gecis"):
        tur = "alan" if _has(t, *W_ZONE) else "kamera"
        if _has(t, "ortalama", "en uzun"):
            olcut = "ortalama_sure"
        elif _has(t, *W_DWELL, "vakit", "zaman", "toplam sure"):
            olcut = "toplam_sure"
        else:
            olcut = "kisi"
        return out("en_yogun_yerler", olcut=olcut, tur=tur, adet=adet)

    # 8. One place and a move or a route: the suffix says the direction
    if len(places) == 1 and (_has(t, *W_MOVE) or _has(t, *W_ROUTE)) and not _has(t, *W_DWELL):
        p = places[0].name
        into = dirs.get(p) == "to" or _has(t, "nereden", "nerden", "gelen", "geldi", "gelmis", "gelin")
        if dirs.get(p) == "from":
            into = False
        if _has(t, *W_COUNT) and dirs.get(p) != "from" and not _has(t, "nereye", "nereden", "nerden"):
            return out("kisi_sayisi", yer=p)        # "kac kisinin yolu mutfaga dustu"
        return out("gecisler", nereye=p, adet=adet) if into else out("gecisler", nereden=p, adet=adet)

    # 9. Most used routes
    if _has(t, *W_ROUTE):
        return out("en_cok_rotalar", adet=adet)

    # 10. All moves
    if not places and _has(t, *W_MOVE_ALONE):
        return out("gecisler", adet=adet)

    # 11. How long people stay (also "kac kisi ne kadar durmus": the answer has both)
    if _has(t, *W_DWELL):
        return out("kalis_suresi", yer=places[0].name if places else None)

    # 12. How many people
    if _has(t, *W_COUNT) or _has(t, "kac", "sayi", "kisi"):
        return out("kisi_sayisi", yer=places[0].name if places else None)

    # 13. General summary
    if _has(t, *W_SUMMARY):
        return out("oturum_ozeti")

    # A bare place name: tell what happened there
    if places:
        return out("kalis_suresi", yer=places[0].name)
    return None
