"""
Question answering over a recorded session (Faz 6).

The numbers are never computed by a language model. This module holds a fixed set
of "tools": small, tested functions on top of analytics/stats.py that each answer
one kind of question ("how many people", "how long did they stay", "which route
was used most"...). A question is first turned into (tool, arguments), either by
the keyword rules in qa_rules.py or by Gemini (qa_gemini.py); then the tool runs
here and builds the answer text and the table behind it.

    engine = QueryEngine(stats.load_session(path))
    ans = engine.run("kalis_suresi", {"yer": "Mutfak"})
    ans.text   -> "Mutfak: 23 kişi, 31 ziyaret. Ortalama kalış 2 dk 10 sn ..."
    ans.table  -> the rows the text was made from (shown under the answer)
    ans.facts  -> the same numbers as a dict (what Gemini is allowed to repeat)
"""
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analytics import stats


# --------------------------------------------------------------------- helpers

def fmt_dur(s: float) -> str:
    s = float(s)
    if s < 60:
        return f"{s:.0f} sn"
    if s < 3600:
        return f"{int(s // 60)} dk {int(s % 60):02d} sn"
    return f"{int(s // 3600)} sa {int(s % 3600 // 60):02d} dk"


_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def norm(text: str) -> str:
    """Lower case, Turkish letters folded to ASCII, punctuation to spaces: 'Mutfak'ta' -> 'mutfakta'."""
    text = str(text).replace("I", "ı").replace("İ", "i").lower().translate(_FOLD)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def pretty(name: str) -> str:
    return str(name).replace("_", " ")


@dataclass
class Answer:
    text: str
    tool: Optional[str] = None
    args: dict = field(default_factory=dict)
    table: Optional[pd.DataFrame] = None
    facts: dict = field(default_factory=dict)
    source: str = "kural"          # kural | gemini | yardım | hata
    ok: bool = True                # False: the question was not understood / could not be answered
    note: str = ""                 # e.g. "Gemini'nin cümlesi sayı denetiminden geçmedi"
    seconds: float = 0.0           # time to answer


_SOFT = {"k": "g", "t": "d", "p": "b", "c": "c"}


def aliases_of(name: str) -> List[str]:
    """
    Normalised forms of a place name, with Turkish consonant softening before a
    vowel suffix: 'Mutfak' -> ['mutfak', 'mutfag'] so 'mutfağa' and 'mutfağın' match.
    """
    n = norm(name)
    out = [n]
    if n and n[-1] in _SOFT and _SOFT[n[-1]] != n[-1]:
        out.append(n[:-1] + _SOFT[n[-1]])
    return out


@dataclass
class Place:
    name: str                      # display name: "Mutfak" or "Mutfak / kahve makinesi"
    kind: str                      # "cam" or "zone"
    keys: List                     # camera ids, or zone column values ("Mutfak / kahve_makinesi")
    aliases: List[str]             # normalised names the question may use


# --------------------------------------------------------------------- engine

class QueryEngine:
    """Answers tool calls on one session. gap / min_dwell are the dashboard's settings."""

    def __init__(self, sess: stats.Session, gap: Optional[float] = None, min_dwell: float = 1.0,
                 now: Optional[float] = None):
        self.sess = sess
        self.sp = float(sess.meta.get("sample_period", 0.5))
        self.gap = float(gap if gap is not None else sess.meta.get("visit_gap", 5.0))
        self.min_dwell = float(min_dwell)
        self.now = now if now is not None else sess.last_time
        self.places = self._build_places()
        self.lines = [(int(c), n) for c, info in sess.cameras.items() for n in (info.get("lines") or {})]
        self.line_aliases = {a: n for _, n in self.lines for a in aliases_of(n)}
        self.tools: Dict[str, Callable[..., Answer]] = {
            "oturum_ozeti": self.oturum_ozeti, "kisi_sayisi": self.kisi_sayisi,
            "kalis_suresi": self.kalis_suresi, "en_yogun_yerler": self.en_yogun_yerler,
            "gecisler": self.gecisler, "en_cok_rotalar": self.en_cok_rotalar,
            "rota_kullanimi": self.rota_kullanimi, "yogunluk_zamani": self.yogunluk_zamani,
            "giris_cikis": self.giris_cikis, "simdi_gorunen": self.simdi_gorunen,
            "kisi_rotasi": self.kisi_rotasi,
        }

    # ---------------------------------------------------------------- places

    def _build_places(self) -> Dict[str, Place]:
        places: Dict[str, Place] = {}
        short: Dict[str, List[str]] = {}
        for cam, info in self.sess.cameras.items():
            cname = info.get("name", f"cam{cam}")
            places[cname] = Place(cname, "cam", [cam], aliases_of(cname))
            for z in (info.get("zones") or {}):
                full = f"{cname} / {z}"
                disp = f"{cname} / {pretty(z)}"
                places[disp] = Place(disp, "zone", [full], aliases_of(f"{cname} {z}"))
                short.setdefault(z, []).append(full)
        # A zone name alone ("kahve makinesi") means that zone in every camera that has it
        for z, fulls in short.items():
            disp = pretty(z)
            if disp in places:          # same name as a camera: the camera wins
                continue
            places[disp] = Place(disp, "zone", fulls, aliases_of(z))
        return places

    def place_names(self) -> List[str]:
        return list(self.places)

    def find_place(self, name) -> Optional[Place]:
        """Exact display name first, then a normalised match ('mutfak' -> 'Mutfak')."""
        if name is None:
            return None
        if name in self.places:
            return self.places[name]
        n = norm(name)
        for p in self.places.values():
            if n in p.aliases or n == norm(p.name):
                return p
        return None

    def places_in(self, text: str) -> List[Tuple[int, Place]]:
        """Places mentioned in a question, in the order they appear, as (position, place)."""
        return [(pos, p) for pos, p, _ in self.place_mentions(text)]

    def place_mentions(self, text: str) -> List[Tuple[int, Place, str]]:
        """
        Places mentioned in a question as (position, place, suffix), in order.
        Longest names win ("Mutfak / masa" over "Mutfak"); Turkish suffixes are allowed
        after a name and returned ("koridordan" -> "dan"), letters before it are not.
        """
        t = " " + norm(text) + " "
        found, taken = [], []
        cands = sorted(((a, p) for p in self.places.values() for a in p.aliases), key=lambda x: -len(x[0]))
        for alias, p in cands:
            for m in re.finditer(r"(?<=\s)" + re.escape(alias) + r"([a-z]*)", t):
                span = (m.start(), m.start() + len(alias))
                if any(s < span[1] and span[0] < e for s, e in taken):
                    continue
                taken.append(span)
                found.append((span[0], p, m.group(1)))
        seen, out = set(), []
        for pos, p, suf in sorted(found, key=lambda x: x[0]):
            if p.name not in seen:
                seen.add(p.name)
                out.append((pos, p, suf))
        return out

    # ---------------------------------------------------------------- data

    def _pos(self, son_dakika=None) -> pd.DataFrame:
        pos = self.sess.positions
        if pos.empty or not son_dakika or self.now is None:
            return pos
        return pos[pos["t"] >= self.now - 60.0 * float(son_dakika)]

    def _visits(self, pos: pd.DataFrame, kind: str) -> pd.DataFrame:
        if kind == "cam":
            v = stats.visits(pos, "cam", self.gap, self.sp)
        else:
            v = stats.visits(stats.zone_samples(pos, self.sess.cameras), "zone", self.gap, self.sp)
        return v[v["dwell"] >= self.min_dwell] if not v.empty else v

    def _place_visits(self, pos: pd.DataFrame, place: Place) -> pd.DataFrame:
        v = self._visits(pos, place.kind)
        return v[v["place"].isin(place.keys)] if not v.empty else v

    def _cam_name(self, p) -> str:
        """Camera id (int, or float after pandas row access) -> camera name; zone names as they are."""
        if isinstance(p, (int, np.integer)) or (isinstance(p, (float, np.floating)) and float(p).is_integer()):
            return self.sess.cam_name(int(p))
        return pretty(p)

    def _fmt_t(self, t: float) -> str:
        if self.sess.is_video:              # minutes:seconds since the first person was seen
            r = max(0.0, float(t) - float(self.sess.positions["t"].min()))
            return f"{int(r // 60):02d}:{int(r % 60):02d}"
        return time.strftime("%H:%M", time.localtime(t))

    def _overlap_note(self) -> str:
        """Cameras that see the same area: a 'route' between them is not a walk."""
        pairs = self.sess.meta.get("topology", {}).get("overlapping") or []
        if not pairs:
            return ""
        names = ", ".join(f"{self.sess.cam_name(a)}–{self.sess.cam_name(b)}" for a, b in pairs)
        return (f" Not: bu oturumda aynı alanı gören kameralar var ({names}); aralarındaki geçişler gerçek "
                f"bir yürüyüş değil, aynı kişinin önce birinde sonra diğerinde görünmesi olabilir.")

    @staticmethod
    def _window(son_dakika) -> str:
        if not son_dakika:
            return ""
        m = float(son_dakika)
        return f"Son {m / 60:g} saatte: " if m >= 60 and m % 60 == 0 else f"Son {m:g} dakikada: "

    def _no_data(self, tool, args, why="Bu aralıkta kimse görülmedi.") -> Answer:
        return Answer(self._window(args.get("son_dakika")) + why, tool, args, facts={"sonuc": why})

    def _unknown_place(self, tool, args, name) -> Answer:
        known = ", ".join(self.place_names())
        return Answer(f"“{name}” diye bir yer bulamadım. Bu oturumdaki yerler: {known}.", tool, args,
                      ok=False, facts={"hata": "bilinmeyen yer", "yerler": self.place_names()})

    # ---------------------------------------------------------------- entry point

    def run(self, tool: str, args: Optional[dict] = None) -> Answer:
        args = {k: v for k, v in (args or {}).items() if v not in (None, "", [])}
        fn = self.tools.get(tool)
        if fn is None:
            return Answer(f"“{tool}” diye bir hesap yok.", tool, args, ok=False, source="hata")
        t0 = time.perf_counter()
        try:
            ans = fn(**args)
        except TypeError as e:          # unexpected argument from the LLM
            return Answer(f"Hesap yapılamadı: {e}", tool, args, ok=False, source="hata")
        ans.tool, ans.args = tool, args
        ans.seconds = time.perf_counter() - t0
        return ans

    # ---------------------------------------------------------------- tools

    def oturum_ozeti(self, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"son_dakika": son_dakika}
        if pos.empty:
            return self._no_data("oturum_ozeti", args)
        v = self._visits(pos, "cam")
        ds = stats.dwell_summary(v)
        span = float(pos["t"].max() - pos["t"].min())
        people = int(pos["pid"].nunique())
        busiest = self._cam_name(ds.iloc[0]["place"]) if not ds.empty else "-"
        avg = float(v["dwell"].mean()) if not v.empty else 0.0
        text = (f"{self._window(son_dakika)}{people} farklı kişi görüldü, {len(v)} kamera ziyareti oldu. "
                f"Kayıt süresi {fmt_dur(span)}. Bir kamerada ortalama kalış {fmt_dur(avg)}. "
                f"En çok zaman geçirilen kamera: {busiest}.")
        table = pd.DataFrame({"Kamera": ds["place"].map(self._cam_name), "Kişi": ds["people"],
                              "Ziyaret": ds["visits"], "Ortalama kalış": ds["avg_s"].map(fmt_dur),
                              "Toplam": ds["total_s"].map(fmt_dur)})
        return Answer(text, table=table, facts={"kisi": people, "ziyaret": len(v), "sure": fmt_dur(span),
                                                "ortalama_kalis": fmt_dur(avg), "en_yogun_kamera": busiest})

    def kisi_sayisi(self, yer=None, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"yer": yer, "son_dakika": son_dakika}
        w = self._window(son_dakika)
        if yer is None:
            if pos.empty:
                return self._no_data("kisi_sayisi", args)
            n = int(pos["pid"].nunique())
            per = pos.groupby("cam")["pid"].nunique()
            table = pd.DataFrame({"Kamera": [self._cam_name(c) for c in per.index], "Kişi": per.values})
            return Answer(f"{w}Toplam {n} farklı kişi görüldü.", table=table,
                          facts={"kisi": n, **{self._cam_name(c): int(k) for c, k in per.items()}})
        place = self.find_place(yer)
        if place is None:
            return self._unknown_place("kisi_sayisi", args, yer)
        v = self._place_visits(pos, place)
        n, nv = (int(v["pid"].nunique()), len(v)) if not v.empty else (0, 0)
        table = pd.DataFrame({"Kişi": v["pid"].map(lambda p: f"P{p}"),
                              "Giriş": v["start"].map(self._fmt_t), "Kalış": v["dwell"].map(fmt_dur)}) \
            if not v.empty else None
        return Answer(f"{w}{place.name}: {n} farklı kişi görüldü ({nv} ziyaret).", table=table,
                      facts={"yer": place.name, "kisi": n, "ziyaret": nv})

    def kalis_suresi(self, yer=None, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"yer": yer, "son_dakika": son_dakika}
        w = self._window(son_dakika)
        if yer is None:
            v = self._visits(pos, "cam")
            if v.empty:
                return self._no_data("kalis_suresi", args)
            ds = stats.dwell_summary(v)
            table = pd.DataFrame({"Kamera": ds["place"].map(self._cam_name), "Kişi": ds["people"],
                                  "Ziyaret": ds["visits"], "Ortalama": ds["avg_s"].map(fmt_dur),
                                  "Medyan": ds["median_s"].map(fmt_dur), "En uzun": ds["max_s"].map(fmt_dur)})
            parts = "; ".join(f"{self._cam_name(r.place)} {fmt_dur(r.avg_s)} ({r.people} kişi)"
                              for r in ds.itertuples())
            avg = float(v["dwell"].mean())
            return Answer(f"{w}Bir kamerada ortalama kalış {fmt_dur(avg)}. Kamera kamera ortalama: {parts}.",
                          table=table, facts={"ortalama_kalis": fmt_dur(avg), **{
                              self._cam_name(r.place): {"ortalama": fmt_dur(r.avg_s), "kisi": int(r.people)}
                              for r in ds.itertuples()}})
        place = self.find_place(yer)
        if place is None:
            return self._unknown_place("kalis_suresi", args, yer)
        v = self._place_visits(pos, place)
        if v.empty:
            return self._no_data("kalis_suresi", args, f"{place.name} alanında kimse görülmedi.")
        people, nv = int(v["pid"].nunique()), len(v)
        avg, med, mx, tot = (float(v["dwell"].mean()), float(v["dwell"].median()),
                             float(v["dwell"].max()), float(v["dwell"].sum()))
        longest = int(v.loc[v["dwell"].idxmax(), "pid"])
        text = (f"{w}{place.name}: {people} kişi, {nv} ziyaret. Ortalama kalış {fmt_dur(avg)}, "
                f"medyan {fmt_dur(med)}, en uzun {fmt_dur(mx)} (P{longest}). "
                f"Toplam geçirilen süre {fmt_dur(tot)}.")
        table = pd.DataFrame({"Kişi": v["pid"].map(lambda p: f"P{p}"), "Giriş": v["start"].map(self._fmt_t),
                              "Kalış": v["dwell"].map(fmt_dur)}).sort_values("Kişi", key=lambda s: s.str[1:].astype(int))
        return Answer(text, table=table, facts={
            "yer": place.name, "kisi": people, "ziyaret": nv, "ortalama": fmt_dur(avg), "medyan": fmt_dur(med),
            "en_uzun": fmt_dur(mx), "en_uzun_kalan": f"P{longest}", "toplam": fmt_dur(tot)})

    def en_yogun_yerler(self, olcut="kisi", tur="kamera", adet=5, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"olcut": olcut, "tur": tur, "adet": adet, "son_dakika": son_dakika}
        kind = "zone" if tur == "alan" else "cam"
        v = self._visits(pos, kind)
        if v.empty:
            why = "Tanımlı alanlarda kimse görülmedi." if kind == "zone" else "Bu aralıkta kimse görülmedi."
            if kind == "zone" and not any(p.kind == "zone" for p in self.places.values()):
                why = "Bu oturumda alan tanımlı değil."
            return self._no_data("en_yogun_yerler", args, why)
        col = {"kisi": "people", "toplam_sure": "total_s", "ortalama_sure": "avg_s"}.get(olcut, "people")
        ds = stats.dwell_summary(v).sort_values([col, "total_s"], ascending=False).head(int(adet))
        label = {"people": "kişi", "total_s": "toplam süre", "avg_s": "ortalama kalış"}[col]

        def val(r):
            return f"{int(r.people)} kişi" if col == "people" else fmt_dur(getattr(r, col))
        rows = list(ds.itertuples())
        top = rows[0]
        rest = ", ".join(f"{self._cam_name(r.place)} ({val(r)})" for r in rows[1:])
        what = "alan" if kind == "zone" else "kamera"
        text = (f"{self._window(son_dakika)}{label.capitalize()} bakımından en yoğun {what}: "
                f"{self._cam_name(top.place)} ({val(top)}).") + (f" Sonra: {rest}." if rest else "")
        table = pd.DataFrame({what.capitalize(): ds["place"].map(self._cam_name), "Kişi": ds["people"],
                              "Ziyaret": ds["visits"], "Ortalama": ds["avg_s"].map(fmt_dur),
                              "Toplam": ds["total_s"].map(fmt_dur)})
        return Answer(text, table=table, facts={"olcut": label, "sira": [
            {"yer": self._cam_name(r.place), "kisi": int(r.people), "ortalama": fmt_dur(r.avg_s),
             "toplam": fmt_dur(r.total_s)} for r in rows]})

    def _transitions(self, pos, src: Optional[Place], dst: Optional[Place]) -> pd.DataFrame:
        kind = "zone" if (src and src.kind == "zone") or (dst and dst.kind == "zone") else "cam"
        v = self._visits(pos, kind)
        tr = stats.transitions(v)
        if tr.empty:
            return tr
        if src is not None:
            tr = tr[tr["src"].isin(src.keys)]
        if dst is not None:
            tr = tr[tr["dst"].isin(dst.keys)]
        return tr

    def gecisler(self, nereden=None, nereye=None, adet=5, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"nereden": nereden, "nereye": nereye, "adet": adet, "son_dakika": son_dakika}
        src, dst = self.find_place(nereden), self.find_place(nereye)
        for given, found in ((nereden, src), (nereye, dst)):
            if given is not None and found is None:
                return self._unknown_place("gecisler", args, given)
        w = self._window(son_dakika)
        tr = self._transitions(pos, src, dst)
        overlap = self.sess.meta.get("topology", {}).get("overlapping")
        if tr.empty and src and dst and src.kind == dst.kind == "cam" and src.name != dst.name:
            # No direct move (e.g. a corridor in between): count people who went from one to the other
            via = self.rota_kullanimi([src.name, dst.name], son_dakika)
            if via.facts.get("kisi"):
                via.text = (f"{w}{src.name} → {dst.name} doğrudan geçiş yok (arada başka kamera var). "
                            f"Önce {src.name}, sonra {dst.name} kamerasında görülen {via.facts['kisi']} kişi var.")
                via.facts = {"nereden": src.name, "nereye": dst.name, "dogrudan_gecis": 0,
                             "sirasiyla_giden_kisi": via.facts["kisi"]}
                return via
        if tr.empty:
            what = (f"{src.name} → {dst.name}" if src and dst else
                    f"{src.name} çıkışlı" if src else f"{dst.name} yönüne" if dst else "kameralar arası")
            why = f"{what} geçiş görülmedi."
            if overlap and not (src or dst):
                why += " (Bu oturumdaki kameralar aynı alanı görüyor; aynı anda görünmek geçiş sayılmaz.)"
            return self._no_data("gecisler", args, why)
        ts = stats.transition_summary(tr).head(int(adet))
        table = pd.DataFrame({"Nereden": ts["src"].map(self._cam_name), "Nereye": ts["dst"].map(self._cam_name),
                              "Kaç kez": ts["count"], "Kişi": [int(tr[(tr["src"] == r.src) & (tr["dst"] == r.dst)]
                                                                   ["pid"].nunique()) for r in ts.itertuples()],
                              "Medyan süre": ts["median_s"].map(fmt_dur)})
        if src and dst:
            n, people, med = len(tr), int(tr["pid"].nunique()), float(tr["seconds"].median())
            text = (f"{w}{src.name} → {dst.name} geçişi {n} kez yapıldı ({people} farklı kişi). "
                    f"Aradaki süre medyan {fmt_dur(med)}.{self._overlap_note()}")
            return Answer(text, table=table, facts={"nereden": src.name, "nereye": dst.name, "kez": n,
                                                    "kisi": people, "medyan_sure": fmt_dur(med)})
        rows = list(table.itertuples(index=False))
        lst = ", ".join(f"{r[0]} → {r[1]} ({r[2]} kez)" for r in rows)
        head = (f"{src.name} sonrası en çok gidilen yerler" if src else
                f"{dst.name} öncesi en çok gelinen yerler" if dst else "En sık geçişler")
        return Answer(f"{w}{head}: {lst}.{self._overlap_note()}", table=table, facts={"gecisler": [
            {"nereden": r[0], "nereye": r[1], "kez": int(r[2]), "kisi": int(r[3])} for r in rows]})

    def _routes(self, pos) -> pd.DataFrame:
        return stats.route_counts(self._visits(pos, "cam"), name=self._cam_name, min_dwell=self.min_dwell)

    def en_cok_rotalar(self, adet=5, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"adet": adet, "son_dakika": son_dakika}
        rc = self._routes(pos)
        if rc.empty:
            why = "Birden fazla kamerada görülen kimse yok, rota çıkmadı."
            if self.sess.meta.get("topology", {}).get("overlapping"):
                why += " (Bu oturumdaki kameralar aynı alanı görüyor.)"
            return self._no_data("en_cok_rotalar", args, why)
        total = int(rc["people"].sum())
        top = rc.head(int(adet))
        first = top.iloc[0]
        rest = "; ".join(f"{r.route} ({r.people} kişi)" for r in top.iloc[1:].itertuples())
        text = (f"{self._window(son_dakika)}En çok kullanılan rota: {first['route']} "
                f"({first['people']} kişi, rotası olan {total} kişinin %{100 * first['people'] / total:.0f}'i).")
        text += f" Sonrakiler: {rest}." if rest else ""
        text += self._overlap_note()
        table = pd.DataFrame({"Rota": top["route"], "Kişi": top["people"],
                              "Kimler": top["pids"].map(lambda ps: ", ".join(f"P{p}" for p in ps[:12]) +
                                                        (" …" if len(ps) > 12 else ""))})
        return Answer(text, table=table, facts={"rotasi_olan_kisi": total, "rotalar": [
            {"rota": r.route, "kisi": int(r.people)} for r in top.itertuples()]})

    def rota_kullanimi(self, yerler: List[str], son_dakika=None) -> Answer:
        """People who visited the given places in this order (other places may come between)."""
        args = {"yerler": yerler, "son_dakika": son_dakika}
        ps = []
        for y in yerler:
            p = self.find_place(y)
            if p is None:
                return self._unknown_place("rota_kullanimi", args, y)
            if p.kind != "cam":
                return Answer("Rota sorusu şimdilik kameralar üzerinden yapılabiliyor "
                              f"({p.name} bir alan).", ok=False, facts={"hata": "alan rotası desteklenmiyor"})
            ps.append(p)
        v = self._visits(self._pos(son_dakika), "cam")
        want = [p.keys[0] for p in ps]
        who = []
        for pid, grp in (v.sort_values("start").groupby("pid") if not v.empty else []):
            i = 0
            for place in grp["place"]:
                if i < len(want) and place == want[i]:
                    i += 1
            if i == len(want):
                who.append(int(pid))
        route = " → ".join(p.name for p in ps)
        text = (f"{self._window(son_dakika)}{route} sırasıyla (arada başka yer olabilir) geçen "
                f"{len(who)} kişi var.")
        table = pd.DataFrame({"Kişi": [f"P{p}" for p in who]}) if who else None
        return Answer(text, table=table, facts={"rota": route, "kisi": len(who)})

    def yogunluk_zamani(self, dilim_dk=None, yer=None, son_dakika=None) -> Answer:
        pos = self._pos(son_dakika)
        args = {"dilim_dk": dilim_dk, "yer": yer, "son_dakika": son_dakika}
        if yer is not None:
            place = self.find_place(yer)
            if place is None:
                return self._unknown_place("yogunluk_zamani", args, yer)
            if place.kind == "cam":
                pos = pos[pos["cam"].isin(place.keys)]
            else:
                zs = stats.zone_samples(pos, self.sess.cameras)
                pos = zs[zs["zone"].isin(place.keys)]
        if pos.empty:
            return self._no_data("yogunluk_zamani", args)
        span = float(pos["t"].max() - pos["t"].min())
        if dilim_dk:
            b = 60.0 * float(dilim_dk)
        else:
            b = 3600 if span > 6 * 3600 else 900 if span > 2 * 3600 else 300 if span > 1200 else 60
        # Wall clock: bins on the clock (09:00, 09:15...). Video: from the start of the recording.
        anchor = float(self.sess.positions["t"].min()) if self.sess.is_video else 0.0
        bins = np.floor((pos["t"] - anchor) / b) * b + anchor
        occ = pos.groupby(bins)["pid"].nunique().rename("people").reset_index().rename(columns={"t": "bin"})
        occ = occ.sort_values(["people", "bin"], ascending=[False, True])
        top = occ.iloc[0]
        where = f"{self.find_place(yer).name}: " if yer else ""
        label = f"{self._fmt_t(top['bin'])}–{self._fmt_t(top['bin'] + b)}"
        quiet = occ.iloc[-1]
        size = f"{b / 3600:g} saatlik" if b >= 3600 else f"{b / 60:g} dakikalık"
        text = (f"{self._window(son_dakika)}{where}En kalabalık zaman {label} ({size} dilimlerle): "
                f"{int(top['people'])} farklı kişi. En sakin dilim {self._fmt_t(quiet['bin'])}–"
                f"{self._fmt_t(quiet['bin'] + b)}: {int(quiet['people'])} kişi.")
        table = occ.sort_values("bin").assign(Dilim=lambda d: d["bin"].map(
            lambda t: f"{self._fmt_t(t)}–{self._fmt_t(t + b)}"))[["Dilim", "people"]].rename(columns={"people": "Kişi"})
        return Answer(text, table=table, facts={"en_kalabalik": label, "kisi": int(top["people"]),
                                                "dilim": size, "en_sakin": self._fmt_t(quiet["bin"]),
                                                "en_sakin_kisi": int(quiet["people"])})

    def giris_cikis(self, cizgi=None, son_dakika=None) -> Answer:
        args = {"cizgi": cizgi, "son_dakika": son_dakika}
        if not self.lines:
            return Answer("Bu oturumda sayaç çizgisi (kapı) tanımlı değil; giriş-çıkış sayılamıyor.",
                          facts={"hata": "sayaç çizgisi yok"})
        ev = stats.line_events(self._pos(son_dakika), self.sess.cameras)
        if cizgi is not None:
            known = {**{norm(n): n for _, n in self.lines}, **self.line_aliases}
            if norm(cizgi) not in known:
                return Answer(f"“{cizgi}” diye bir sayaç çizgisi yok. Çizgiler: "
                              f"{', '.join(n for _, n in self.lines)}.", ok=False, facts={"hata": "bilinmeyen çizgi"})
            ev = ev[ev["line"] == known[norm(cizgi)]] if not ev.empty else ev
        summ = stats.line_summary(ev)
        if summ.empty:
            return self._no_data("giris_cikis", args, "Sayaç çizgisinden geçen olmadı.")
        recs = summ.to_dict("records")
        parts = [f"{pretty(r['line'])} ({self.sess.cam_name(r['cam'])}): {int(r['in'])} giriş, "
                 f"{int(r['out'])} çıkış, fark {int(r['net'])}" for r in recs]
        text = self._window(son_dakika) + "; ".join(parts) + ". (Tek kapı varsa fark = şu an içerideki kişi sayısı.)"
        table = pd.DataFrame({"Çizgi": summ["line"].map(pretty), "Kamera": summ["cam"].map(self.sess.cam_name),
                              "Giriş": summ["in"], "Çıkış": summ["out"], "Fark": summ["net"]})
        return Answer(text, table=table, facts={"cizgiler": [
            {"cizgi": pretty(r["line"]), "giris": int(r["in"]), "cikis": int(r["out"]), "fark": int(r["net"])}
            for r in recs]})

    def simdi_gorunen(self) -> Answer:
        if self.now is None:
            return self._no_data("simdi_gorunen", {})
        cur = stats.visible_now(self.sess.positions, self.now)
        n = len({p for ps in cur.values() for p in ps})
        live = not self.sess.is_video and time.time() - self.now < 60
        when = "Şu an" if live else "Kaydın sonunda"
        if not n:
            return Answer(f"{when} görünen kimse yok.", facts={"kisi": 0})
        parts = "; ".join(f"{self.sess.cam_name(c)}: {len(ps)} kişi ({', '.join(f'P{p}' for p in ps)})"
                          for c, ps in sorted(cur.items()))
        return Answer(f"{when} {n} kişi görünüyor. {parts}.", facts={
            "kisi": n, **{self.sess.cam_name(c): len(ps) for c, ps in cur.items()}})

    def kisi_rotasi(self, kisi) -> Answer:
        pid = int(re.sub(r"\D", "", str(kisi)) or -1)
        r = stats.routes(self._visits(self.sess.positions, "cam"), name=self._cam_name, min_dwell=self.min_dwell)
        row = r[r["pid"] == pid] if not r.empty else r
        if row.empty:
            return Answer(f"P{pid} bu oturumda görülmedi.", ok=True, facts={"kisi": f"P{pid}", "sonuc": "yok"})
        row = row.iloc[0]
        text = (f"P{pid}: ilk {self._fmt_t(row['first_seen'])}, son {self._fmt_t(row['last_seen'])} görüldü. "
                f"Rota: {row['route']}. Toplam görünür süre {fmt_dur(row['time_in_view_s'])}.")
        return Answer(text, facts={"kisi": f"P{pid}", "rota": row["route"],
                                   "ilk": self._fmt_t(row["first_seen"]), "son": self._fmt_t(row["last_seen"]),
                                   "sure": fmt_dur(row["time_in_view_s"])})

    # ---------------------------------------------------------------- help

    def examples(self) -> List[str]:
        cams = [p.name for p in self.places.values() if p.kind == "cam"]
        zones = [p.name for p in self.places.values() if p.kind == "zone" and "/" not in p.name]
        ex = ["Toplam kaç kişi geldi?", "En kalabalık saat hangisi?", "En çok hangi rota kullanıldı?"]
        if cams:
            ex.append(f"{cams[-1]} kamerasında ortalama ne kadar kalınmış?")
        if len(cams) >= 2:
            ex.append(f"{cams[0]} → {cams[1]} arası kaç kişi geçti?")
        if zones:
            ex.append(f"{zones[0].capitalize()} alanında kaç kişi durdu?")
        if self.lines:
            ex.append("Kapıdan kaç giriş çıkış oldu?")
        ex += ["En çok vakit geçirilen yer neresi?", "Son 30 dakikada kaç kişi vardı?"]
        return ex

    def help_answer(self, question: str = "") -> Answer:
        lst = "\n".join(f"• {e}" for e in self.examples())
        return Answer("Bu soruyu anlayamadım. Şu tür sorular sorabilirsin:\n" + lst, source="yardım", ok=False)
