"""
Gemini as the question reader (Faz 6), over the free Gemini API (REST, no extra package).

Gemini never computes a number. One question takes at most two requests:
  1. Gemini reads the question and picks a tool from qa.QueryEngine with its
     arguments (function calling). The tool runs here, on our data.
  2. Gemini turns the tool's result into a short Turkish sentence.
     Number check: every number in that sentence must appear in the tool's result
     (or in the question). If one does not, the sentence is thrown away and the
     tool's own template text is shown instead.

What is sent to Google: the question, the session's camera / zone / line names,
and the tool's result (counts, durations, anonymous ids like P12). No images.
Note: on the free tier Google may use what is sent to improve its products.

The key is read from the GEMINI_API_KEY environment variable or from a line
GEMINI_API_KEY=... in the project's .env file (which git ignores). The model
can be changed with GEMINI_MODEL.
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, List, Optional

import requests

from analytics.qa import Answer, QueryEngine

API = "https://generativelanguage.googleapis.com/v1beta"
# Measured (Dec 2026, free key): flash-lite answers in ~2 s; flash-latest was often "overloaded" (503).
# If the first model is overloaded the next one is tried.
DEFAULT_MODELS = ("gemini-flash-lite-latest", "gemini-flash-latest")
ROOT = Path(__file__).resolve().parents[2]


class GeminiError(RuntimeError):
    pass


def load_key(env_file: Path = ROOT / ".env") -> Optional[str]:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                return v.strip().strip('"').strip("'")
    return None


def _post(url: str, headers: dict, body: dict, timeout: float = 30.0, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException as e:
            raise GeminiError(f"Gemini'ye bağlanılamadı ({type(e).__name__}). İnternet bağlantısını kontrol edin.")
        if r.status_code in (500, 503) and attempt < retries:     # "model overloaded": usually brief
            time.sleep(1.5 * (attempt + 1))
            continue
        break
    if r.status_code == 503:
        raise GeminiError("Gemini şu an aşırı yoğun (503); biraz sonra tekrar deneyin.")
    if r.status_code == 429:
        raise GeminiError("Gemini ücretsiz kotası doldu; biraz sonra tekrar deneyin.")
    if r.status_code in (401, 403):
        raise GeminiError("Gemini API anahtarı geçersiz ya da yetkisiz.")
    if r.status_code >= 400:
        try:
            msg = r.json().get("error", {}).get("message", "")[:200]
        except ValueError:
            msg = r.text[:200]
        raise GeminiError(f"Gemini hata verdi ({r.status_code}): {msg}")
    return r.json()


# --------------------------------------------------------------------- tool descriptions

def tool_declarations(engine: QueryEngine) -> List[dict]:
    """The QueryEngine tools as Gemini function declarations, with this session's place names."""
    places = engine.place_names()
    yer = {"type": "string", "enum": places, "description": "Kamera ya da alan adı (listeden)."}
    son = {"type": "number", "description": "Sadece kaydın son N dakikası. 'son 1 saat' = 60."}
    adet = {"type": "integer", "description": "Kaç satır listelensin (varsayılan 5)."}

    def fn(name, desc, props=None, required=None):
        d = {"name": name, "description": desc}
        if props:
            d["parameters"] = {"type": "object", "properties": props}
            if required:
                d["parameters"]["required"] = required
        return d

    decls = [
        fn("oturum_ozeti", "Genel özet: kaç kişi, kaç ziyaret, süre, ortalama kalış, en yoğun kamera.",
           {"son_dakika": son}),
        fn("kisi_sayisi", "Kaç farklı kişi görüldü: toplamda ya da bir kamerada / alanda.",
           {"yer": yer, "son_dakika": son}),
        fn("kalis_suresi", "İnsanların bir yerde ne kadar kaldığı (ortalama, medyan, en uzun, toplam) ve "
           "orada kaç kişi olduğu. yer verilmezse kamera kamera ortalamalar.", {"yer": yer, "son_dakika": son}),
        fn("en_yogun_yerler", "Yerlerin sıralaması: en çok kişi, en çok toplam süre ya da en uzun ortalama kalış.",
           {"olcut": {"type": "string", "enum": ["kisi", "toplam_sure", "ortalama_sure"]},
            "tur": {"type": "string", "enum": ["kamera", "alan"], "description": "Kameralar mı alanlar mı."},
            "adet": adet, "son_dakika": son}),
        fn("gecisler", "Bir yerden diğerine geçişler: kaç kez, kaç kişi, aradaki süre. İkisi de verilirse o "
           "geçiş; sadece nereden verilirse oradan sonra gidilen yerler; hiçbiri yoksa en sık geçişler.",
           {"nereden": yer, "nereye": yer, "adet": adet, "son_dakika": son}),
        fn("en_cok_rotalar", "En çok kullanılan rotalar (kişilerin uğradığı kameraların sırası) ve kaç kişi.",
           {"adet": adet, "son_dakika": son}),
        fn("rota_kullanimi", "Verilen kameralara bu sırayla uğrayan kişi sayısı (arada başka yer olabilir).",
           {"yerler": {"type": "array", "items": yer}, "son_dakika": son}, ["yerler"]),
        fn("yogunluk_zamani", "En kalabalık ve en sakin zaman dilimi (farklı kişi sayısına göre).",
           {"dilim_dk": {"type": "number", "description": "Dilim uzunluğu (dakika); boşsa otomatik."},
            "yer": yer, "son_dakika": son}),
        fn("simdi_gorunen", "Şu an (ya da kaydın sonunda) hangi kamerada kim görünüyor."),
        fn("kisi_rotasi", "Tek bir kişinin (P12 gibi) rotası ve ne zaman görüldüğü.",
           {"kisi": {"type": "integer", "description": "Kişi numarası, P12 için 12."}}, ["kisi"]),
    ]
    if engine.lines:
        decls.append(fn("giris_cikis", "Kapı / sayaç çizgisinden kaç giriş ve çıkış oldu, aradaki fark.",
                        {"cizgi": {"type": "string", "enum": sorted({n for _, n in engine.lines})},
                         "son_dakika": son}))
    return decls


def system_prompt(engine: QueryEngine) -> str:
    s = engine.sess
    cams = ", ".join(c["name"] for c in s.meta.get("cameras", []))
    zones = [p for p in engine.place_names() if engine.places[p].kind == "zone"]
    kind = "bir video kaydı" if s.is_video else "canlı sistem kaydı"
    return (
        "Bir ofisteki anonim kişi akışı istatistiklerini soran kullanıcılara yardım ediyorsun. "
        "Kişiler sadece numarayla (P1, P2...) tutulur. "
        f"Oturum: {kind}. Kameralar: {cams}. "
        + (f"Alanlar: {', '.join(zones)}. " if zones else "Alan tanımlı değil. ")
        + (f"Sayaç çizgileri: {', '.join(n for _, n in engine.lines)}. " if engine.lines else "")
        + "Kurallar: Her soruda sayıyı kendin hesaplama veya tahmin etme; uygun aracı çağır. "
        "Yer adlarını sadece verilen listeden seç. Soru bu araçlarla cevaplanamıyorsa kısaca söyle ve sayı verme. "
        "Aracın sonucunu Türkçe, 1-3 kısa cümleyle anlat; sadece sonuçtaki sayıları kullan, "
        "yeni sayı hesaplama, yuvarlama veya birim çevirme yapma. Sonuçta olmayan bilgi veya yorum ekleme."
    )


# --------------------------------------------------------------------- number check

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set:
    return {n.replace(",", ".").lstrip("0") or "0" for n in _NUM.findall(text)}


def numbers_ok(sentence: str, allowed_text: str) -> bool:
    """Every number in `sentence` also appears in `allowed_text`."""
    return _numbers(sentence) <= _numbers(allowed_text)


# --------------------------------------------------------------------- client

class GeminiReader:
    def __init__(self, engine: QueryEngine, key: Optional[str] = None, model: Optional[str] = None,
                 phrase: bool = True, post: Callable = _post):
        self.engine = engine
        self.key = key if key is not None else load_key()
        env = os.environ.get("GEMINI_MODEL")
        self.models = [model] if model else ([env] if env else list(DEFAULT_MODELS))
        self.model = self.models[0]
        self.phrase = phrase
        self.post = post
        self.requests = 0

    @property
    def available(self) -> bool:
        return bool(self.key)

    def _call(self, contents, tool_mode="AUTO") -> dict:
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt(self.engine)}]},
            "contents": contents,
            "tools": [{"functionDeclarations": tool_declarations(self.engine)}],
            "toolConfig": {"functionCallingConfig": {"mode": tool_mode}},
            "generationConfig": {"temperature": 0},
        }
        for i, m in enumerate(self.models):
            self.requests += 1
            try:
                resp = self.post(f"{API}/models/{m}:generateContent",
                                 {"x-goog-api-key": self.key, "Content-Type": "application/json"}, body)
                self.model = m
                break
            except GeminiError as e:
                if "503" not in str(e) or i == len(self.models) - 1:
                    raise
        try:
            return resp["candidates"][0]["content"]
        except (KeyError, IndexError):
            reason = (resp.get("promptFeedback") or {}).get("blockReason") or "boş cevap"
            raise GeminiError(f"Gemini cevap vermedi ({reason}).")

    def choose(self, question: str):
        """Ask Gemini which tool to call. Returns (model content, [(name, args)])."""
        content = self._call([{"role": "user", "parts": [{"text": question}]}])
        calls = [(p["functionCall"]["name"], p["functionCall"].get("args") or {})
                 for p in content.get("parts", []) if "functionCall" in p]
        return content, calls

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        if not self.available:
            raise GeminiError("Gemini API anahtarı yok (GEMINI_API_KEY).")
        content, calls = self.choose(question)
        if not calls:
            said = " ".join(p.get("text", "") for p in content.get("parts", [])).strip()
            ans = self.engine.help_answer(question)
            if said and not _NUM.search(said):          # an explanation with no numbers is safe to show
                ans.text = said + "\n\n" + ans.text
            ans.source, ans.seconds = "gemini", time.perf_counter() - t0
            return ans

        answers = [self.engine.run(name, args) for name, args in calls[:3]]
        main = answers[0]
        template = " ".join(a.text for a in answers)
        if self.phrase and all(a.ok for a in answers):
            responses = [{"functionResponse": {"name": a.tool, "response": {
                "metin": a.text, "veriler": a.facts}}} for a in answers]
            final = self._call([{"role": "user", "parts": [{"text": question}]}, content,
                                {"role": "user", "parts": responses}], tool_mode="NONE")
            sentence = " ".join(p.get("text", "") for p in final.get("parts", []) if "text" in p).strip()
            allowed = template + " " + json.dumps([a.facts for a in answers], ensure_ascii=False) + " " + question
            if sentence and numbers_ok(sentence, allowed):
                main.text = sentence
            else:
                main.text = template
                main.note = "Gemini'nin cümlesi sayı denetiminden geçmedi; hesaplanan metin gösteriliyor."
        else:
            main.text = template
        if len(answers) > 1:
            main.facts = {"cagrilar": [{"arac": a.tool, **a.facts} for a in answers]}
        main.source, main.seconds = "gemini", time.perf_counter() - t0
        main.args = {"cagrilar": [{"arac": a.tool, **a.args} for a in answers]} if len(answers) > 1 else main.args
        return main


def list_models(key: Optional[str] = None) -> List[str]:
    """Models this key can use for generateContent (to pick GEMINI_MODEL)."""
    key = key or load_key()
    r = requests.get(f"{API}/models", headers={"x-goog-api-key": key}, timeout=30)
    r.raise_for_status()
    return [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]
