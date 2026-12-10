"""
Question box (Faz 6): the tools give the known numbers on hand-made data, the
keyword rules read Turkish questions, and Gemini's sentence is only shown when its
numbers come from our result. Gemini is replaced by a fake: no network, no key.
Run:  python tests/test_faz6_qa.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from analytics import qa_rules, stats  # noqa: E402
from analytics.assistant import Assistant  # noqa: E402
from analytics.qa import QueryEngine, aliases_of, norm  # noqa: E402
from analytics.qa_gemini import GeminiError, GeminiReader, numbers_ok  # noqa: E402

SP = 0.5


def walk(pid, cam, t0, t1, x0=100, y0=100, x1=110, y1=100):
    ts = np.arange(t0, t1 + 1e-9, SP)
    f = (ts - t0) / max(1e-9, t1 - t0)
    return pd.DataFrame({"t": ts, "cam": cam, "pid": pid, "x": x0 + f * (x1 - x0), "y": y0 + f * (y1 - y0)})


def session():
    """
    Cameras: 0 Giriş (door line), 1 Koridor, 2 Mutfak (zone 'kahve_makinesi' on the left half).
    P1: Giriş -> Koridor -> Mutfak (60 s at the coffee machine)
    P2: Giriş -> Koridor -> Mutfak (20 s, right half: not at the machine)
    P3: Giriş -> Koridor
    Everyone enters through the door (top -> bottom); nobody leaves.
    """
    door = lambda pid, t0: walk(pid, 0, t0, t0 + 4, 600, 300, 600, 700)  # noqa: E731
    pos = pd.concat([
        door(1, 0), walk(1, 1, 10, 20), walk(1, 2, 30, 89.5, 100, 400, 120, 400),
        door(2, 5), walk(2, 1, 15, 25), walk(2, 2, 35, 54.5, 900, 400, 920, 400),
        door(3, 8), walk(3, 1, 18, 30),
    ], ignore_index=True).sort_values("t").reset_index(drop=True)
    meta = {"clock": "video", "origin": 0.0, "sample_period": SP, "visit_gap": 5.0,
            "topology": {"overlapping": []}, "cameras": [
                {"id": 0, "name": "Giriş", "lines": {"kapi": [[300, 500], [980, 500]]}},
                {"id": 1, "name": "Koridor"},
                {"id": 2, "name": "Mutfak", "zones": {"kahve_makinesi": [[0, 0], [500, 0], [500, 720], [0, 720]]}}]}
    return stats.Session(Path("."), meta, pos, pd.DataFrame())


def test_tools_give_known_numbers():
    e = QueryEngine(session())
    assert e.run("kisi_sayisi", {}).facts["kisi"] == 3
    assert e.run("kisi_sayisi", {"yer": "Mutfak"}).facts["kisi"] == 2
    k = e.run("kalis_suresi", {"yer": "kahve makinesi"}).facts
    assert k["kisi"] == 1 and k["ortalama"] == "1 dk 00 sn"          # 59.5 s + one 0.5 s sample
    m = e.run("kalis_suresi", {"yer": "Mutfak"}).facts
    assert m["kisi"] == 2 and m["en_uzun_kalan"] == "P1"
    g = e.run("gecisler", {"nereden": "Koridor", "nereye": "Mutfak"}).facts
    assert g["kez"] == 2 and g["kisi"] == 2
    # Giriş -> Mutfak has no direct move (Koridor between): people who went from one to the other
    via = e.run("gecisler", {"nereden": "Giriş", "nereye": "Mutfak"}).facts
    assert via["dogrudan_gecis"] == 0 and via["sirasiyla_giden_kisi"] == 2
    r = e.run("en_cok_rotalar", {}).facts["rotalar"]
    assert r[0] == {"rota": "Giriş → Koridor → Mutfak", "kisi": 2} and r[1]["kisi"] == 1
    assert e.run("rota_kullanimi", {"yerler": ["Giriş", "Mutfak"]}).facts["kisi"] == 2
    d = e.run("giris_cikis", {}).facts["cizgiler"][0]
    assert (d["giris"], d["cikis"], d["fark"]) == (3, 0, 3)
    top = e.run("en_yogun_yerler", {"olcut": "toplam_sure"}).facts["sira"][0]
    assert top["yer"] == "Mutfak"
    # last 1 minute of the recording (t >= 29.5): only the kitchen and P3's corridor end
    assert e.run("kisi_sayisi", {"son_dakika": 1}).facts["kisi"] == 3
    assert e.run("kisi_sayisi", {"yer": "Giriş", "son_dakika": 1}).facts["kisi"] == 0
    assert e.run("kisi_rotasi", {"kisi": 3}).facts["rota"].startswith("Giriş")
    bad = e.run("kisi_sayisi", {"yer": "Banyo"})
    assert not bad.ok and "Banyo" in bad.text


def test_turkish_names_and_suffixes():
    assert norm("Mutfak'ta İÇERİ Çalışma") == "mutfakta iceri calisma"
    assert aliases_of("Mutfak") == ["mutfak", "mutfag"]                 # mutfağa, mutfağın
    e = QueryEngine(session())
    found = [(p.name, suf) for _, p, suf in e.place_mentions("Girişten mutfağa kaç kişi gitti?")]
    assert found == [("Giriş", "ten"), ("Mutfak", "a")]
    assert qa_rules.direction("ten") == "from" and qa_rules.direction("a") == "to"
    assert qa_rules.time_window("son yarim saat") == 30 and qa_rules.time_window("son 2 saatte") == 120


def test_rules_read_questions():
    e = QueryEngine(session())
    cases = {
        "Mutfakta kaç kişi vardı?": ("kisi_sayisi", {"yer": "Mutfak"}),
        "Kahve makinesinde ortalama ne kadar kalınıyor?": ("kalis_suresi", {"yer": "kahve makinesi"}),
        "Mutfağa koridordan kaç kişi geçti?": ("gecisler", {"nereden": "Koridor", "nereye": "Mutfak"}),
        "En çok hangi rota kullanılmış?": ("en_cok_rotalar", {}),
        "Kapıdan kaç kişi girdi?": ("giris_cikis", {"cizgi": "kapi"}),
        "Giriş kamerasında kaç kişi var?": ("kisi_sayisi", {"yer": "Giriş"}),   # a camera, not the door
        "Son 30 dakikada kaç kişi geldi?": ("kisi_sayisi", {"son_dakika": 30.0}),
        "P3 nereye gitti?": ("kisi_rotasi", {"kisi": 3}),
    }
    for q, want in cases.items():
        assert qa_rules.parse(q, e) == want, (q, qa_rules.parse(q, e))
    for q in ("Mutfakta kaç kadın vardı?", "Yarın kaç kişi gelir?", "Hava nasıl?"):
        assert qa_rules.parse(q, e) is None, q
    for q in ("Banyoda ne kadar kalınmış?", "C9 kamerasında kaç kişi var?"):   # unknown place: the tool says so
        tool, args = qa_rules.parse(q, e)
        assert not e.run(tool, args).ok, q
    assert qa_rules.parse("En kalabalık kamera hangisi?", e)[0] == "en_yogun_yerler"
    assert qa_rules.parse("Kapıdan kaç kişi geçti?", e) == ("giris_cikis", {"cizgi": "kapi"})  # a line, not a place


class FakeGemini:
    """Stands in for the HTTP call: answers from a script, records what was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __call__(self, url, headers, body):
        self.sent.append(body)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return {"candidates": [{"content": {"role": "model", "parts": r}}]}


def call(name, **args):
    return [{"functionCall": {"name": name, "args": args}}]


def test_gemini_numbers_are_checked():
    e = QueryEngine(session())
    # good sentence: every number is in our result
    fake = FakeGemini(call("kisi_sayisi", yer="Mutfak"), [{"text": "Mutfakta 2 farklı kişi görülmüş."}])
    ans = GeminiReader(e, key="test", post=fake).ask("mutfakta kim vardı")
    assert ans.text == "Mutfakta 2 farklı kişi görülmüş." and ans.tool == "kisi_sayisi" and not ans.note
    sent = fake.sent[0]
    assert "Mutfak" in str(sent["tools"]) and fake.sent[1]["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"
    # invented number: the sentence is thrown away, our own text is shown
    fake = FakeGemini(call("kisi_sayisi", yer="Mutfak"), [{"text": "Mutfakta 7 kişi vardı."}])
    ans = GeminiReader(e, key="test", post=fake).ask("mutfakta kim vardı")
    assert ans.text.startswith("Mutfak: 2 farklı kişi") and "sayı denetimi" in ans.note
    # no tool chosen and a number in the text: not shown, example questions instead
    fake = FakeGemini([{"text": "Yaklaşık 40 kişi."}])
    ans = GeminiReader(e, key="test", post=fake).ask("bir şiir yaz")
    assert not ans.ok and "40" not in ans.text
    assert numbers_ok("Ortalama 1 dk 00 sn.", "Ortalama kalış 1 dk 00 sn") and not numbers_ok("3 kişi", "2 kişi")


def test_assistant_modes_and_fallback():
    e = QueryEngine(session())
    never = FakeGemini()                         # fails the test if called (pop from empty list)
    a = Assistant(e, "kural", GeminiReader(e, key="test", post=never)).ask("Mutfakta kaç kişi vardı?")
    assert a.source == "kural" and a.facts["kisi"] == 2
    # otomatik: rules first; Gemini only for what they do not understand
    a = Assistant(e, "otomatik", GeminiReader(e, key="test", post=never)).ask("Mutfakta kaç kişi vardı?")
    assert a.source == "kural" and not never.sent
    fake = FakeGemini(call("en_cok_rotalar"), [{"text": "En sık rota Giriş → Koridor → Mutfak, 2 kişi."}])
    a = Assistant(e, "otomatik", GeminiReader(e, key="test", post=fake)).ask("millet hangi sırayla dolaşıyor")
    assert a.source == "gemini" and a.tool == "en_cok_rotalar"
    # gemini mode with the quota used up: the rules answer, with a note
    fake = FakeGemini(GeminiError("Gemini ücretsiz kotası doldu; biraz sonra tekrar deneyin."))
    a = Assistant(e, "gemini", GeminiReader(e, key="test", post=fake)).ask("Mutfakta kaç kişi vardı?")
    assert a.source == "kural" and a.facts["kisi"] == 2 and "kota" in a.note
    # things we do not measure are refused before Gemini is asked
    a = Assistant(e, "gemini", GeminiReader(e, key="test", post=never)).ask("Yarın mutfak kalabalık olur mu?")
    assert not a.ok and not never.sent and "gelecek" in a.text
    # no key: rules only, and the user is told why
    a = Assistant(e, "otomatik", GeminiReader(e, key="", post=never)).ask("bir şiir yaz")
    assert not a.ok and "anahtar" in a.note


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
