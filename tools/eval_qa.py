"""
How well does the question box understand questions? (Faz 6)

Runs the questions in tools/qa_questions.py through the keyword rules, Gemini, or
both (rules first, Gemini for the rest), and counts:
    doğru      the right tool with the right arguments, or (out of scope) no number given
    yanlış     a wrong tool / argument, or a number for a question that has none (dangerous)
    anlamadı   an in-scope question that got "I did not understand" (safe, but unhelpful)
Since every number comes from a tested tool, a right call means a right number.

    python tools/eval_qa.py                       # rules only (no key needed)
    python tools/eval_qa.py --mode all            # rules, Gemini, both (needs GEMINI_API_KEY)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from analytics import qa_rules, stats  # noqa: E402
from analytics.qa import QueryEngine  # noqa: E402
from analytics.qa_gemini import GeminiError, GeminiReader, load_key  # noqa: E402
from qa_questions import DEFAULTS, OPTIONAL, Q, Q_TEST, SIGNIFICANT  # noqa: E402

DEMO = ROOT / "output" / "sessions" / "20261120_090000_demo_ofis_sentetik"


def canon(engine, tool, args):
    """Arguments in a comparable form: places by resolved name, defaults filled in, numbers as float."""
    a = {**DEFAULTS.get(tool, {}), **{k: v for k, v in (args or {}).items() if v not in (None, "", [])}}
    out = {}
    for k, v in a.items():
        if k in ("yer", "nereden", "nereye"):
            p = engine.find_place(v)
            out[k] = p.name if p else f"?{v}"
        elif k == "yerler":
            out[k] = tuple((engine.find_place(x).name if engine.find_place(x) else f"?{x}") for x in v)
        elif k in ("son_dakika", "dilim_dk"):
            out[k] = float(v)
        elif k in ("kisi", "adet"):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def matches(engine, got, expected) -> bool:
    tool, args = got
    for etool, eargs in expected:
        if tool != etool:
            continue
        g, e = canon(engine, tool, args), canon(engine, etool, eargs)
        if all(g.get(k) == e.get(k) for k in SIGNIFICANT) and \
                all(g.get(k) == e[k] for k in OPTIONAL if k in e):
            return True
    return False


def judge(engine, call, answer_ok, expected):
    if expected is None:
        return "doğru" if (call is None or not answer_ok) else "yanlış"
    if call is None:
        return "anlamadı"
    return "doğru" if matches(engine, call, expected) else "yanlış"


def run_rules(engine, q):
    t0 = time.perf_counter()
    call = qa_rules.parse(q, engine)
    ok = engine.run(*call).ok if call else False
    return call, ok, time.perf_counter() - t0, ""


def run_gemini(engine, reader, q, delay):
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            ans = reader.ask(q)
            dt = time.perf_counter() - t0
            time.sleep(delay)
            if ans.tool is None:
                return None, False, dt, ans.note
            calls = ans.args.get("cagrilar") if isinstance(ans.args, dict) else None
            call = (ans.tool, ans.args) if not calls else (calls[0]["arac"], {k: v for k, v in calls[0].items()
                                                                              if k != "arac"})
            return call, ans.ok, dt, ans.note + (f" [cevap: {ans.text}]")
        except GeminiError as e:
            if "kota" in str(e) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            return None, False, 0.0, f"HATA: {e}"


def evaluate(engine, mode, reader=None, delay=4.0, questions=Q):
    rows = []
    for q, expected in questions:
        if mode == "kural":
            call, ok, dt, note = run_rules(engine, q)
            src = "kural"
        elif mode == "gemini":
            call, ok, dt, note = run_gemini(engine, reader, q, delay)
            src = "gemini"
        else:                       # otomatik: rules first
            call, ok, dt, note = run_rules(engine, q)
            src = "kural"
            if call is None:
                call, ok, dt2, note = run_gemini(engine, reader, q, delay)
                dt += dt2
                src = "gemini"
        verdict = judge(engine, call, ok, expected)
        rows.append({"soru": q, "kapsam_disi": expected is None, "sonuc": verdict, "kaynak": src,
                     "cagri": list(call) if call else None, "sure_sn": round(dt, 3), "not": note})
        print(f"  [{verdict:8s}] {src:6s} {dt:5.2f}s  {q}  ->  {call}")
    return rows


def summary(rows):
    n = len(rows)
    ins = [r for r in rows if not r["kapsam_disi"]]
    out = [r for r in rows if r["kapsam_disi"]]

    def pct(xs, v):
        return 100.0 * sum(r["sonuc"] == v for r in xs) / max(1, len(xs))
    times = sorted(r["sure_sn"] for r in rows)
    return {"soru": n, "dogru_%": round(pct(rows, "doğru"), 1), "yanlis_%": round(pct(rows, "yanlış"), 1),
            "anlamadi_%": round(pct(rows, "anlamadı"), 1),
            "kapsam_ici_dogru_%": round(pct(ins, "doğru"), 1),
            "kapsam_disi_dogru_red_%": round(pct(out, "doğru"), 1),
            "medyan_sure_sn": round(times[n // 2], 3), "en_uzun_sure_sn": round(times[-1], 3),
            "gemini_istegi": sum(r["kaynak"] == "gemini" for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=str(DEMO))
    ap.add_argument("--mode", choices=["kural", "gemini", "otomatik", "all"], default="kural")
    ap.add_argument("--set", choices=["dev", "test"], default="test",
                    help="dev = the questions the rules were tuned on, test = held-out questions")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between Gemini requests (free quota)")
    ap.add_argument("--out", default=str(ROOT / "output" / "eval_qa.json"))
    args = ap.parse_args()
    if not (Path(args.session) / "meta.json").is_file():
        sys.exit(f"Oturum yok: {args.session}  (önce: python tools/make_demo_session.py)")
    engine = QueryEngine(stats.load_session(Path(args.session)))
    modes = ["kural", "gemini", "otomatik"] if args.mode == "all" else [args.mode]
    reader = None
    if any(m != "kural" for m in modes):
        if not load_key():
            sys.exit("GEMINI_API_KEY yok (.env dosyasına GEMINI_API_KEY=... yazın).")
        reader = GeminiReader(engine)
        print(f"Gemini modeli: {reader.model}")
    results = {}
    for m in modes:
        print(f"\n=== {m} ===")
        rows = evaluate(engine, m, reader, args.delay, Q if args.set == "dev" else Q_TEST)
        results[m] = {"ozet": summary(rows), "sorular": rows}
        print(json.dumps(results[m]["ozet"], ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
