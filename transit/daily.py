"""Jedna doba strumienia na zapisanym stanie modelu: to robi serwer co noc.

    python -m transit.daily --state results/moj_stan --day 2026-11-26
    python -m transit.daily --state results/moj_stan --day 2026-11-27 --init student/model.pkl

Kroki:
  1. wczytaj stan z <state>/state.pkl (model);
     gdy go nie ma: model z --init (plik .pkl) albo nowy z --model (build_model()),
  2. przepuść wszystkie zdarzenia dnia przez model: start_day (rozkład dnia), obserwacje,
     pytania, odpowiedzi,
  3. pytania bez odpowiedzi (np. przystanek pominięty przez feed) przepadają z końcem dnia,
  4. zapisz prognozy do <state>/predictions/<dzień>.parquet i nowy stan (atomowo).

Stan musi dać się zapisać (pickle) i nie może przekraczać config.MAX_STATE_MB.
Między dobami nic poza stanem nie przetrwa: zmienne globalne w kodzie studenta
nie są przenoszone (na serwerze każda doba to osobny proces).

Kody wyjścia: 0 ok, 1 błąd modelu, 2 stanu nie da się zapisać, 3 stan za duży, 4 zła doba.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import math
import os
import pickle
import sys
import threading
import time
from pathlib import Path

import pandas as pd

from . import config, evaluate, stream

STATE_FILE = "state.pkl"
_DEEP_STACK = 128 * 1024 * 1024   # drzewa (HoeffdingTree, ARF) to głęboko zagnieżdżone obiekty
_DEEP_RECURSION = 100_000


def _deep(fn, *args):
    """Wywołuje fn w wątku z dużym stosem i wysokim limitem rekurencji."""
    out: dict = {}

    def target():
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(_DEEP_RECURSION)
        try:
            out["v"] = fn(*args)
        except BaseException as e:  # noqa: BLE001  (przekazujemy dalej w wątku głównym)
            out["e"] = e
        finally:
            sys.setrecursionlimit(old)

    prev = threading.stack_size(_DEEP_STACK)
    try:
        t = threading.Thread(target=target)
        t.start()
        t.join()
    finally:
        threading.stack_size(prev)
    if "e" in out:
        raise out["e"]
    return out["v"]


def _py_dumps(obj) -> bytes:
    buf = io.BytesIO()
    pickle._Pickler(buf, protocol=pickle.DEFAULT_PROTOCOL).dump(obj)  # czysty Python: limit = sys.setrecursionlimit
    return buf.getvalue()


def dumps(obj) -> bytes:
    """pickle.dumps; dla bardzo głębokich obiektów (drzewa) zapasowo wersja w czystym Pythonie,
    bo szybki pickle w C ma stały limit zagnieżdżenia, którego nie da się podnieść."""
    try:
        return pickle.dumps(obj)
    except RecursionError:
        return _deep(_py_dumps, obj)


def loads(data: bytes):
    """pickle.loads nie jest rekurencyjny; _deep tylko na wypadek głębokiego __setstate__."""
    try:
        return pickle.loads(data)
    except RecursionError:
        return _deep(pickle.loads, data)


class DailyError(Exception):
    code = 1


class NotPicklable(DailyError):
    code = 2


class StateTooLarge(DailyError):
    code = 3


class BadDay(DailyError):
    code = 4


def load_model(spec: str):
    """'baseline:<nazwa>' albo '<moduł>:<funkcja>' zwracająca model River."""
    import importlib

    from .baselines import BASELINES
    mod, _, fn = spec.partition(":")
    if mod == "baseline":
        return BASELINES[fn]()
    return getattr(importlib.import_module(mod), fn or "build_model")()


def check_interface(model) -> None:
    missing = [m for m in ("predict_one", "learn_one") if not callable(getattr(model, m, None))]
    if missing:
        raise DailyError(f"model nie ma metod: {', '.join(missing)}")


def load_state(state_dir: Path) -> dict | None:
    p = state_dir / STATE_FILE
    if not p.exists():
        return None
    s = pickle.loads(p.read_bytes())
    s["model"] = loads(s["model"])
    return s


def new_state(spec: str, init: Path | None) -> dict:
    try:
        if init is not None:
            model = loads(Path(init).read_bytes())
            source = str(init)
        else:
            model = load_model(spec)
            source = spec
    except Exception as e:
        what = f"wczytanie {init}" if init is not None else f"utworzenie modelu ({spec})"
        raise DailyError(f"{what} nie powiodło się: {type(e).__name__}: {e}") from e
    check_interface(model)
    return {"model": model, "pending": {}, "meta": {"source": source, "first_day": None, "last_day": None,
                                                    "history": []}}


def dumps_model(model) -> bytes:
    """Model jako bajty; sprawdza, czy da się zapisać i czy nie jest za duży."""
    try:
        model_bytes = dumps(model)
    except Exception as e:
        raise NotPicklable(f"modelu nie da się zapisać (pickle): {e}. "
                           "Używaj zwykłych funkcji (def) zamiast lambd i nie trzymaj w modelu otwartych plików.")
    mb = len(model_bytes) / 1e6   # limit dotyczy modelu; pytania bez odpowiedzi zapisuje serwer
    if mb > config.MAX_STATE_MB:
        raise StateTooLarge(f"model po dobie ma {mb:.1f} MB (pickle), limit {config.MAX_STATE_MB} MB")
    return model_bytes


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def process_day(state_dir: Path, day: str, spec: str = "student.model:build_model", init: Path | None = None,
                state: dict | None = None, quiet: bool = False,
                unanswered: bool = False) -> tuple[pd.DataFrame, dict]:
    """Przetwarza dobę `day`. Zwraca (prognozy, nowy stan).

    `state` pozwala pominąć wczytywanie z dysku (pełny przebieg lokalny), ale zapis i tak
    idzie przez pickle, więc model po dobie jest dokładnie tym, co odczyta następna doba.
    `unanswered`: prognozy zawierają też pytania bez odpowiedzi (y_true = NaN), dla sędziego."""
    state_dir.mkdir(parents=True, exist_ok=True)
    if state is None:
        state = load_state(state_dir) or new_state(spec, init)
    meta = state["meta"]
    if meta["last_day"] is not None and day <= meta["last_day"]:
        raise BadDay(f"doba {day} jest nie późniejsza niż ostatnio przetworzona ({meta['last_day']})")

    t0 = time.time()
    events = stream.window_events(day)
    try:
        pred = evaluate.run(state["model"], iter(events), progress_every=0, pending=state["pending"],
                            unanswered=unanswered)
    except Exception as e:
        raise DailyError(f"błąd modelu w dobie {day}: {type(e).__name__}: {e}") from e
    # dzień zamknięty: odpowiedzi nie przechodzą na następny
    expired = int(pred["y_true"].isna().sum()) if unanswered and len(pred) else len(state["pending"])
    state["pending"].clear()
    seconds = time.time() - t0

    nonfinite = int((~pred["y_pred"].map(math.isfinite)).sum()) if len(pred) else 0
    meta.update(first_day=meta["first_day"] or day, last_day=day)
    info = {"day": day, "events": len(events), "answers": len(pred) - (expired if unanswered else 0), "expired": expired,
            "pending": len(state["pending"]), "nonfinite": nonfinite, "seconds": round(seconds, 1)}
    meta["history"].append(info)

    model_bytes = dumps_model(state["model"])
    info["model_mb"] = round(len(model_bytes) / 1e6, 2)
    blob = pickle.dumps({**state, "model": model_bytes})

    (state_dir / "predictions").mkdir(exist_ok=True)
    pred.to_parquet(state_dir / "predictions" / f"{day}.parquet", index=False)
    _write_atomic(state_dir / STATE_FILE, blob)
    _write_atomic(state_dir / "model.pkl", model_bytes)   # wygoda: sam model (dashboard, zgłoszenie)

    if not quiet:
        mae = (pred["y_pred"] - pred["y_true"]).abs().mean() if len(pred) else float("nan")
        print(f"  {day}: {len(events):>7} zdarzeń, {len(pred) - (expired if unanswered else 0):>6} odpowiedzi, MAE {mae:6.1f} s, "
              f"{seconds:5.1f} s, model {info['model_mb']:.1f} MB", flush=True)
    # następna doba dostaje stan odczytany z pickle, tak jak na serwerze
    nxt = pickle.loads(blob)
    nxt["model"] = loads(nxt["model"])
    return pred, nxt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", type=Path, required=True, help="katalog stanu (state.pkl, predictions/)")
    p.add_argument("--day", required=True, help="doba do przetworzenia, YYYY-MM-DD")
    p.add_argument("--model", default="student.model:build_model", help="model, gdy nie ma stanu ani --init")
    p.add_argument("--init", type=Path, help="model startowy (.pkl), gdy nie ma stanu")
    a = p.parse_args()
    try:
        dt.date.fromisoformat(a.day)
    except ValueError as e:
        print(f"Zła data: {e}", file=sys.stderr)
        return BadDay.code
    try:
        process_day(a.state, a.day, a.model, a.init)
    except DailyError as e:
        print(f"BŁĄD: {e}", file=sys.stderr)
        return e.code
    return 0


if __name__ == "__main__":
    sys.exit(main())
