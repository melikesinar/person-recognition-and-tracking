"""
The dashboard's question box (Faz 6): Gemini or keyword rules pick the calculation.

In every mode, questions about things the system does not measure (gender, age,
names, the future, other days) are refused first, without asking Gemini: Gemini
sometimes answered those with a related count.

    modes
      "gemini"  Gemini reads every question; on an error (no internet, quota, overload)
                the rules answer instead. Best measured accuracy: the default.
      "kural"   keyword rules only (free, instant, offline)
      "otomatik" rules first; only questions they do not recognise go to Gemini.
                Measured: little better than rules alone, because the rules seldom say
                "I do not understand" - they answer, sometimes wrongly. Kept for the
                record (fewest Gemini requests).
"""
import time
from typing import Optional

from analytics import qa_rules
from analytics.qa import Answer, QueryEngine
from analytics.qa_gemini import GeminiError, GeminiReader

MODES = ("gemini", "kural", "otomatik")


class Assistant:
    def __init__(self, engine: QueryEngine, mode: str = "gemini", gemini: Optional[GeminiReader] = None):
        self.engine = engine
        self.mode = mode
        self.gemini = gemini if gemini is not None else GeminiReader(engine)

    def _rules(self, question: str) -> Optional[Answer]:
        t0 = time.perf_counter()
        parsed = qa_rules.parse(question, self.engine)
        if parsed is None:
            return None
        ans = self.engine.run(*parsed)
        ans.source, ans.seconds = "kural", time.perf_counter() - t0
        return ans

    def _gemini(self, question: str) -> Answer:
        return self.gemini.ask(question)

    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            return self.engine.help_answer()
        if qa_rules.unsupported(question):
            ans = self.engine.help_answer(question)
            ans.text = ("Bu sistem sadece anonim sayıları ve süreleri ölçer (kim, cinsiyet, yaş, kıyafet, isim, "
                        "gelecek tahmini veya başka günlerle karşılaştırma yok).\n\n" + ans.text)
            return ans
        use_gemini = self.mode != "kural" and self.gemini.available
        if self.mode == "gemini" and use_gemini:
            try:
                return self._gemini(question)
            except GeminiError as e:
                ans = self._rules(question) or self.engine.help_answer(question)
                ans.note = f"{e} Kural tabanlı cevap gösteriliyor."
                return ans
        ans = self._rules(question)
        if ans is not None:
            return ans
        if use_gemini:
            try:
                return self._gemini(question)
            except GeminiError as e:
                ans = self.engine.help_answer(question)
                ans.note = str(e)
                return ans
        ans = self.engine.help_answer(question)
        if self.mode != "kural" and not self.gemini.available:
            ans.note = "Gemini anahtarı tanımlı değil; sadece kural tabanlı cevaplar veriliyor."
        return ans
