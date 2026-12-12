"""Szybka walidacja rozwiązania PRZED commitem: to samo, co sprawdzi serwer, w kilka sekund.

    python -m transit.check            # próbka z repozytorium (albo ostatni dzień pobranych danych)
    python -m transit.check --full     # wszystkie pobrane dane (jak na serwerze)

Sprawdza:
  1. czy student/model.py się importuje i build_model() zwraca model z predict_one/learn_one,
     a student/model.pkl (jeśli jest) wczytuje się i ma student/model.json,
  2. czy model przechodzi strumień bez błędów i zwraca skończone liczby,
  3. czy model da się zapisać i odczytać (pickle): serwer przenosi go tak między dobami,
  4. jak wypada na tych samych pytaniach względem modeli odniesienia,
  5. czy pełny przebieg na serwerze zmieści się w limicie czasu.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
import traceback

import pandas as pd

from . import config, daily, data, evaluate, stream
from .baselines import BASELINES

SAMPLE_DIR = config.ROOT / "transit" / "sample"   # początek jednego dnia: stream.make_sample()
SERVER_TIMEOUT_S = 1800
MAX_SUBMISSION_MB = 200    # limit student/model.pkl na serwerze (max_model_mb)
SERVER_SPEED_FACTOR = 1.5   # serwer liczy kilka zgłoszeń naraz: zakładamy, że jest wolniejszy od laptopa
EVENTS_PER_DAY = 160_000     # ~zdarzeń na dobę: pytania + odpowiedzi + obserwacje wszystkich przyjazdów

OK, BAD, WARN = "✅", "❌", "⚠️ "


def n(x) -> str:
    return f"{x:,.0f}".replace(",", " ")


def load_events(full: bool) -> tuple[list, str]:
    days = data.available_days("labels")
    if days and full:
        return list(stream.replay(days)), f"pobrane dane: {len(days)} dni"
    if days:
        return stream.window_events(days[-1]), f"pobrane dane: ostatni dzień {days[-1]}"
    if full:
        print(f"{WARN} brak pobranych danych (python -m transit.download), używam próbki")
    frames = [pd.read_parquet(SAMPLE_DIR / f"{k}.parquet") for k in stream.SAMPLE_PARTS]
    day = (SAMPLE_DIR / "day.txt").read_text().strip()
    return stream.events_from_frames(*frames, day), "próbka z repozytorium"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="student.model:build_model")
    p.add_argument("--full", action="store_true", help="wszystkie pobrane dni zamiast próbki")
    a = p.parse_args()
    failed = False

    # 1. import i interfejs
    try:
        from .run import load_model
        model = load_model(a.model)
        missing = [m for m in ("predict_one", "learn_one") if not callable(getattr(model, m, None))]
        if missing:
            print(f"{BAD} model nie ma metod: {', '.join(missing)}")
            return 1
        print(f"{OK} model zbudowany: {type(model).__name__}")
    except Exception:
        print(f"{BAD} nie udało się zbudować modelu:\n{traceback.format_exc()}")
        return 1

    # 1b. zgłaszany model (student/model.pkl), jeśli jest
    pkl, meta = config.ROOT / "student" / "model.pkl", config.ROOT / "student" / "model.json"
    if pkl.exists():
        raw = pkl.read_bytes()
        if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
            print(f"{BAD} student/model.pkl to wskaźnik Git LFS, nie model: zrób git lfs install && git lfs pull")
            failed = True
        else:
            try:
                until = json.loads(meta.read_text())["trained_until"]
                m = daily.loads(raw)
                daily.check_interface(m)
                lfs = ""
                attrs = config.ROOT / ".gitattributes"
                if not (attrs.exists() and "filter=lfs" in attrs.read_text()):
                    lfs = f" {WARN}brak .gitattributes z Git LFS dla student/*.pkl"
                print(f"{OK} student/model.pkl: {type(m).__name__}, {len(raw) / 1e6:.1f} MB, "
                      f"nauczony do {until}; serwer uczy go dalej od następnej doby{lfs}")
                if len(raw) / 1e6 > MAX_SUBMISSION_MB:
                    print(f"{BAD} model.pkl ma {len(raw) / 1e6:.0f} MB, limit {MAX_SUBMISSION_MB} MB")
                    failed = True
            except FileNotFoundError:
                print(f"{BAD} jest student/model.pkl, ale brak student/model.json: użyj python -m transit.run --export")
                failed = True
            except Exception as e:
                print(f"{BAD} student/model.pkl nie wczytuje się: {type(e).__name__}: {e}")
                failed = True

    # 2. przebieg strumienia
    events, source = load_events(a.full)
    n_events = len(events)
    n_q = sum(isinstance(e, stream.Query) for e in events)
    print(f"   dane: {source}, {n(n_q)} pytań, {n(n_events)} zdarzeń")
    t0 = time.time()
    try:
        pred = evaluate.run(model, iter(events), progress_every=0)
    except Exception:
        print(f"{BAD} błąd w trakcie strumienia:\n{traceback.format_exc()}")
        return 1
    secs = time.time() - t0
    bad = (~pred["y_pred"].map(lambda v: isinstance(v, (int, float)) and math.isfinite(v))).sum()
    if bad:
        print(f"{BAD} {bad} prognoz to NaN/inf: model się rozbiegł? (skala cech, learning rate)")
        failed = True
    else:
        print(f"{OK} {n(len(pred))} prognoz, wszystkie skończone")
    if pred["y_pred"].abs().max() > 7200:
        print(f"{WARN} prognozy przekraczają 2 h (max {pred['y_pred'].abs().max():.0f} s): to podejrzane")

    # 3. zapis modelu: obowiązkowy, serwer przenosi model między dobami przez pickle
    try:
        blob = daily.dumps(model)
        size_mb = len(blob) / 1e6
        daily.loads(blob)
        print(f"{OK} model da się zapisać i odczytać (pickle, {size_mb:.1f} MB)")
        if size_mb > config.MAX_STATE_MB:
            print(f"{BAD} model ma {size_mb:.0f} MB, limit stanu to {config.MAX_STATE_MB} MB")
            failed = True
    except Exception as e:
        print(f"{BAD} modelu nie da się zapisać (pickle): {e}\n"
              "   serwer zapisuje model po każdej dobie: używaj def zamiast lambda")
        failed = True

    # 4. porównanie z modelami odniesienia na tych samych pytaniach
    rows = {"TWÓJ MODEL": evaluate.summarize(pred)}
    for name in ("zero", "current_delay", "stop_hour_mean"):
        rows[f"odniesienie: {name}"] = evaluate.summarize(
            evaluate.run(BASELINES[name](), iter(events), progress_every=0))
    table = pd.DataFrame({k: s["MAE"] for k, s in rows.items()}).T
    table["F1"] = [s.loc["razem", "F1"] for s in rows.values()]
    print("\nMAE [s] (mniej = lepiej) i F1 klasy „spóźniony”:")
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 140):
        print(table.to_string())
    best_ref = table.iloc[1:]["razem"].min()
    mine = table.iloc[0]["razem"]
    verdict = "lepiej" if mine < best_ref else "gorzej"
    print(f"   → {verdict} niż najlepszy model odniesienia ({mine:.1f} vs {best_ref:.1f} s)")
    if not a.full and source.startswith("próbka"):
        print("   (próbka to kilka godzin danych: wyniki są orientacyjne; pełne dane: python -m transit.download)")

    # 5. czas
    speed = n_events / max(secs, 1e-9)
    manifest = config.DATA_DIR / "manifest.json"
    n_days = json.loads(manifest.read_text())["n_days"] if manifest.exists() else 30
    est = n_days * EVENTS_PER_DAY / speed * SERVER_SPEED_FACTOR
    msg = f"{n(speed)} zdarzeń/s → pełny przebieg na serwerze (~{n_days} dni) ≈ {est / 60:.0f} min"
    if est > SERVER_TIMEOUT_S:
        print(f"{BAD} {msg}, limit to {SERVER_TIMEOUT_S // 60} min: model jest za wolny")
        failed = True
    elif est > SERVER_TIMEOUT_S / 2:
        print(f"{WARN} {msg}, limit to {SERVER_TIMEOUT_S // 60} min: niewielki zapas")
    else:
        print(f"{OK} {msg} (limit {SERVER_TIMEOUT_S // 60} min)")

    print(f"\n{BAD + ' są problemy: popraw przed commitem' if failed else OK + ' gotowe do zgłoszenia: git commit + git push'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
