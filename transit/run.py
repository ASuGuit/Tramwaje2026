"""Uruchomienie modelu na strumieniu, doba po dobie, tak jak na serwerze.

Przykłady (z katalogu tramwaje/):
    python -m transit.run                                  # model studenta, wszystkie dni
    python -m transit.run --model baseline:current_delay
    python -m transit.run --name v2 --days 2026-11-25:2026-12-10
    python -m transit.run --all-baselines                  # wszystkie modele odniesienia
    python -m transit.run --export                         # + zapisz student/model.pkl do zgłoszenia
    python -m transit.run --init student/model.pkl --days 2026-12-11:   # dalej od zapisanego modelu

Każda doba to transit.daily.process_day: po dobie stan (model + pytania bez odpowiedzi)
jest zapisywany przez pickle i odczytywany na następną dobę, dokładnie jak na serwerze.

Wyniki: results/<nazwa>/predictions.parquet, summary.csv, ranking.json, run.json, model.pkl, state/

Na końcu dwie tabele: MAE wszystkich pytań z odpowiedzią (jak dotąd) i wynik „jak w rankingu”
(transit/scoring.py): MAE każdego dnia, ich średnia, kursy bez obserwacji liczone następnym
tramwajem linii, bez przerw w danych.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from . import config, daily, data, evaluate, scoring
from .baselines import BASELINES
from .daily import load_model  # noqa: F401  (używane też przez check.py)

SUBMISSION_PKL = config.ROOT / "student" / "model.pkl"
SUBMISSION_META = config.ROOT / "student" / "model.json"
MAX_SUBMISSION_MB = 200   # limit na serwerze (competition.toml: max_model_mb)


def run_one(spec: str, name: str, days: list[str], eval_from: str | None, save_model: bool,
            init: Path | None = None, export: bool = False, unanswered: bool = False) -> pd.DataFrame:
    out = config.RESULTS_DIR / name
    state_dir = out / "state"
    shutil.rmtree(state_dir, ignore_errors=True)
    src = f"{init} (start)" if init else spec
    print(f"\n=== {name}  ({src})  dni: {days[0]} … {days[-1]} ({len(days)})")
    t0 = time.time()
    state = daily.new_state(spec, init)   # daily.DailyError → obsługa w main()
    preds = []
    for d in days:
        pred, state = daily.process_day(state_dir, d, spec, init, state=state, unanswered=True)
        preds.append(pred)
    pred_all = pd.concat(preds, ignore_index=True)   # z pytaniami bez odpowiedzi (y_true = NaN)
    pred = pred_all[pred_all["y_true"].notna()]
    eval_ts = int(pd.Timestamp(eval_from, tz=config.TZ).timestamp()) if eval_from else None
    summary = evaluate.summarize(pred, eval_from_ts=eval_ts)
    ranking = ranking_score(pred_all, eval_from)

    (pred_all if unanswered else pred).to_parquet(out / "predictions.parquet", index=False)
    summary.to_csv(out / "summary.csv")
    (out / "ranking.json").write_text(json.dumps(ranking, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({
        "model": spec, "init": str(init) if init else None, "days": days, "eval_from": eval_from,
        "seconds": round(time.time() - t0, 1), "late_threshold_s": config.LATE_THRESHOLD_S,
        "created": pd.Timestamp.now(tz=config.TZ).isoformat(),
        "model_mb": state["meta"]["history"][-1]["model_mb"],
    }, indent=2))
    model_pkl = state_dir / "model.pkl"
    if save_model:
        shutil.copyfile(model_pkl, out / "model.pkl")
    if export:
        shutil.copyfile(model_pkl, SUBMISSION_PKL)
        SUBMISSION_META.write_text(json.dumps({
            "trained_until": days[-1], "model": spec, "init": str(init) if init else None,
            "created": pd.Timestamp.now(tz=config.TZ).isoformat()}, indent=2))
        mb = SUBMISSION_PKL.stat().st_size / 1e6
        print(f"  zapisano {SUBMISSION_PKL.relative_to(config.ROOT)} ({mb:.1f} MB, nauczony do {days[-1]})")
        if mb > MAX_SUBMISSION_MB:
            print(f"  UWAGA: plik większy niż {MAX_SUBMISSION_MB} MB, serwer go nie przyjmie")

    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160,
                           "display.max_columns", None):
        print(summary)
    print_ranking(ranking)
    print(f"  czas: {time.time() - t0:.0f} s  →  {out}")
    return summary


def ranking_score(pred_all: pd.DataFrame, eval_from: str | None) -> dict:
    """Wynik liczony jak w rankingu (transit/scoring.py, ustawienia domyślne sędziego)."""
    p = pred_all if not eval_from else pred_all[pred_all["service_date"] >= eval_from]
    if p.empty:
        return {}
    df, counts = scoring.prepare(p, scoring.defaults())
    if df.empty:
        return {"counts": counts}
    return {**scoring.summarize(df), "counts": counts}


def print_ranking(r: dict) -> None:
    if "razem" not in r:
        return
    c = r["counts"]
    days = pd.DataFrame({d: {"MAE": v["MAE"], "pytań": v["n"], "następny tramwaj": c[d]["next_tram"],
                             "przerwa w danych": c[d]["outage_excluded"]} for d, v in r["dni"].items()}).T
    days.index = [d[5:] for d in days.index]
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 160):
        print(f"\n  jak w rankingu: MAE = {r['razem']['MAE']:.2f} s (średnia {len(days)} dni; "
              + " · ".join(f"{h} {r[h]['MAE']:.1f}" for h in evaluate.HORIZON_BUCKETS.values() if h in r) + ")")
        print(days.astype({"pytań": int, "następny tramwaj": int, "przerwa w danych": int}).to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="student.model:build_model")
    p.add_argument("--name", help="nazwa uruchomienia (domyślnie z --model)")
    p.add_argument("--days", help="zakres 'od:do' lub lista 'd1,d2' (domyślnie wszystkie dni)")
    p.add_argument("--eval-from", help="liczyć metryki tylko dla pytań od tej daty (model uczy się od początku)")
    p.add_argument("--init", type=Path, help="zacznij od zapisanego modelu (.pkl) zamiast build_model()")
    p.add_argument("--export", action="store_true", help="zapisz model po ostatniej dobie do student/model.pkl")
    p.add_argument("--all-baselines", action="store_true")
    p.add_argument("--no-save-model", action="store_true")
    p.add_argument("--unanswered", action="store_true",
                   help="predictions.parquet także z pytaniami bez odpowiedzi (y_true puste; używa sędzia)")
    a = p.parse_args()

    days = data.parse_days(a.days)
    if not days:
        sys.exit(f"Brak etykiet w {config.DATA_DIR / 'labels'} dla --days={a.days}")
    specs = [f"baseline:{b}" for b in BASELINES] if a.all_baselines else [a.model]
    for spec in specs:
        name = a.name if a.name and len(specs) == 1 else spec.replace("baseline:", "baseline_").replace(
            "student.model:build_model", "student").replace(":", "_")
        try:
            run_one(spec, name, days, a.eval_from, not a.no_save_model, a.init,
                    a.export and not a.all_baselines, a.unanswered)
        except daily.DailyError as e:
            sys.stdout.flush()
            trace = error_trace(e)
            if trace:
                print(trace, file=sys.stderr)
            print(f"BŁĄD: {e}", file=sys.stderr)
            sys.exit(e.code)


def _short_path(path: str) -> str:
    """student/model.py zamiast pełnej ścieżki; biblioteki od nazwy pakietu (river/...)."""
    p = path.replace("\\", "/")
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in p:
            return p.split(marker, 1)[1]
    try:
        return Path(path).resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return p


def error_trace(e: BaseException, limit: int = 12) -> str:
    """Ślad stosu przyczyny błędu: plik, linia i funkcja, BEZ treści kodu.

    Log błędu jest widoczny w publicznym rankingu, więc nie pokazujemy linii kodu,
    tylko miejsca: wystarczy, żeby znaleźć błąd we własnym pliku."""
    import traceback
    cause = e.__cause__
    if cause is None or cause.__traceback__ is None:
        return ""
    frames = [f for f in traceback.extract_tb(cause.__traceback__)
              if not f.filename.startswith("<frozen") and "importlib" not in f.filename]
    if isinstance(cause, SyntaxError) and cause.filename:
        frames.append(traceback.FrameSummary(cause.filename, cause.lineno or 0, "błąd składni"))
    lines = [f"  {_short_path(f.filename)}:{f.lineno}  "
             + (f.name if f.name == "błąd składni" else f"w {f.name}()") for f in frames[-limit:]]
    skipped = len(frames) - len(lines)
    head = "Ślad błędu (ostatnie wywołania, na końcu miejsce błędu):"
    return "\n".join([head] + ([f"  ... ({skipped} wcześniejszych)"] if skipped > 0 else []) + lines)


if __name__ == "__main__":
    main()
