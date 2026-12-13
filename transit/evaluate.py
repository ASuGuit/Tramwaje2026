"""Ewaluacja progresywna z opóźnioną etykietą.

Początek dnia: model.start_day(day), jeśli model ma tę metodę (pytania bez odpowiedzi
z poprzedniego dnia przepadają). Obserwacja: model.observe_one(obs), jeśli model ma tę
metodę. Dla każdego pytania:
model.predict_one(x) w chwili pytania; gdy (później) przyjdzie
odpowiedź: zapis błędu i model.learn_one(x, y). Model nigdy nie widzi odpowiedzi
przed udzieleniem prognozy.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from . import config
from .stream import Answer, DayStart, Observation, Query

HORIZON_BUCKETS = {15: "15 min", 30: "30 min", 60: "1 h", 180: "3 h", 300: "5 h"}


Pending = dict[str, tuple[dict, float, dict]]   # qid -> (x, prognoza, meta): pytania czekające na odpowiedź


def run(model, events, progress_every: int = 20_000, pending: Pending | None = None,
        unanswered: bool = False) -> pd.DataFrame:
    """Przepuszcza zdarzenia przez model; zwraca prognozy pytań, które dostały odpowiedź.

    `pending`: pytania czekające na odpowiedź (słownik modyfikowany w miejscu). DayStart go
    czyści, bo odpowiedzi nigdy nie przechodzą na następny dzień.
    `unanswered`: dopisz też prognozy pytań, które do końca dnia nie dostały odpowiedzi
    (y_true = NaN; sędzia może je ocenić inaczej, np. kolejnym tramwajem linii). Pytania
    te są wtedy usuwane z `pending` (dzień i tak jest zamknięty)."""
    if pending is None:
        pending = {}

    def flush() -> None:
        if unanswered:
            rows.extend({**meta, "qid": qid, "answer_ts": None, "y_pred": y_pred, "y_true": float("nan")}
                        for qid, (_, y_pred, meta) in pending.items())
            pending.clear()

    observe = getattr(model, "observe_one", None)   # opcjonalna: model może ignorować obserwacje
    start_day = getattr(model, "start_day", None)    # opcjonalna: model może ignorować początek dnia
    rows = []
    abs_err, n, t0 = 0.0, 0, time.time()
    for ev in events:
        if isinstance(ev, DayStart):
            flush()
            pending.clear()
            if start_day is not None:
                start_day(ev.day)
        elif isinstance(ev, Observation):
            if observe is not None:
                observe(dict(ev.obs))
        elif isinstance(ev, Query):
            y_pred = model.predict_one(dict(ev.x))
            y_pred = 0.0 if y_pred is None else float(y_pred)
            pending[ev.qid] = (ev.x, y_pred, ev.meta)
        elif isinstance(ev, Answer):
            if ev.qid not in pending:   # pytanie zadane przed początkiem strumienia
                continue
            x, y_pred, meta = pending.pop(ev.qid)
            model.learn_one(dict(x), ev.y)
            rows.append({**meta, "qid": ev.qid, "answer_ts": ev.ts, "y_pred": y_pred, "y_true": ev.y})
            if math.isfinite(y_pred):
                abs_err += abs(y_pred - ev.y)
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"  {n:>8} odpowiedzi | MAE {abs_err / n:6.1f} s | {n / (time.time() - t0):,.0f} zdarzeń/s",
                      flush=True)
    flush()
    return pd.DataFrame(rows)


def summarize(pred: pd.DataFrame, threshold: float = config.LATE_THRESHOLD_S,
              eval_from_ts: int | None = None) -> pd.DataFrame:
    """Metryki dla każdego horyzontu i łącznie. Regresja: MAE, RMSE, bias.
    Klasyfikacja 'spóźniony' (opóźnienie > threshold): precision, recall, F1."""
    df = pred if eval_from_ts is None else pred[pred["asked_ts"] >= eval_from_ts]
    df = df[df["y_true"].notna()]   # pytania bez odpowiedzi (unanswered=True) nie mają wyniku

    def metrics(g: pd.DataFrame) -> pd.Series:
        e = g["y_pred"] - g["y_true"]
        p, t = g["y_pred"] > threshold, g["y_true"] > threshold
        tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec and rec and prec + rec else 0.0
        return pd.Series({
            "n": len(g), "MAE": e.abs().mean(), "RMSE": math.sqrt((e ** 2).mean()), "bias": e.mean(),
            "spóźnione_%": 100 * t.mean(), "accuracy": (p == t).mean(),
            "precision": prec, "recall": rec, "F1": f1,
        })

    out = df.groupby("horizon_min").apply(metrics, include_groups=False)
    out.index = [HORIZON_BUCKETS.get(h, f"{h} min") for h in out.index]
    out.loc["razem"] = metrics(df)
    out["n"] = out["n"].astype(int)
    return out
