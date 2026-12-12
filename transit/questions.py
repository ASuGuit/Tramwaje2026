"""Budowanie pytań z rozkładu.

Pytanie (Query): "o godzinie T tramwaj linii L ma być na przystanku S;
jakie będzie opóźnienie?", zadane w chwili asked_ts = T - horyzont.

Pytania powstają z ROZKŁADU (GTFS), nie z etykiet: losujemy deterministycznie
(hash) ułamek SAMPLE_FRAC planowych przyjazdów linii dziennych danego dnia
i dla każdego zadajemy pytanie z każdym horyzontem, ale tylko gdy chwila pytania
wypada po pierwszym kursie tego dnia (pytania nie przechodzą przez noc). Dzięki temu
pytania są znane z góry, zanim tramwaj przyjedzie. Odpowiedź (faktyczne opóźnienie)
dokleja strumień z etykiet (stream.py); pytanie bez etykiety (np. przystanek
pominięty przez feed) zostaje bez odpowiedzi i nie liczy się do metryk.

Pytanie zawiera wyłącznie informacje z rozkładu i chwilę pytania. Bieżący stan
sieci model zbiera sam ze strumienia obserwacji (stream.Observation).
"""
from __future__ import annotations

import hashlib
import os
import zlib

import pandas as pd

from . import config, data

QUESTION_COLUMNS = [
    "qid", "asked_ts", "horizon_min", "service_date",
    "trip_id", "route_id", "direction_id", "headsign", "stop_id", "stop_name", "stop_sequence",
    "scheduled_ts",
]


def _signature() -> str:
    s = f"v3|{config.HORIZONS_MIN}|{config.SAMPLE_FRAC}|night{config.NIGHT_ROUTE_MIN}"
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _sampled(df: pd.DataFrame) -> pd.Series:
    keys = df["service_date"] + "|" + df["trip_id"] + "|" + df["stop_sequence"].astype(str)
    return keys.map(lambda k: zlib.crc32(k.encode()) % 10_000 < config.SAMPLE_FRAC * 10_000)


def qid(service_date: pd.Series, trip_id: pd.Series, stop_sequence: pd.Series, horizon_min) -> pd.Series:
    return service_date + "|" + trip_id + "|" + stop_sequence.astype(str) + "|" + pd.Series(
        horizon_min, index=service_date.index).astype(str)


def build_questions(day: str) -> pd.DataFrame:
    """Pytania o przyjazdy linii dziennych dnia `day`, zadane nie wcześniej niż pierwszy kurs dnia."""
    try:
        sched = data.schedule(day)
    except FileNotFoundError:  # brak rozkładu obejmującego ten dzień
        return pd.DataFrame(columns=QUESTION_COLUMNS)
    if sched.empty:
        return pd.DataFrame(columns=QUESTION_COLUMNS)
    day_start = int(sched["scheduled_ts"].min())   # pierwszy kurs dnia
    arr = sched[sched["stop_sequence"] > 0]
    arr = arr[_sampled(arr)]
    parts = []
    for h in config.HORIZONS_MIN:
        q = arr.copy()
        q["horizon_min"] = h
        q["asked_ts"] = q["scheduled_ts"] - h * 60
        parts.append(q[q["asked_ts"] >= day_start])
    q = pd.concat(parts, ignore_index=True)
    q["qid"] = qid(q["service_date"], q["trip_id"], q["stop_sequence"], q["horizon_min"])
    return q[QUESTION_COLUMNS].sort_values(["asked_ts", "qid"]).reset_index(drop=True)


def questions(day: str, rebuild: bool = False) -> pd.DataFrame:
    """Pytania doby kursowej z cache (data/questions/).

    Cache nie jest przebudowywany automatycznie: pytania raz zadane się nie zmieniają,
    nawet gdy później pojawi się nowsza wersja rozkładu."""
    cache = config.DATA_DIR / "questions" / f"{day}__{_signature()}.parquet"
    if not rebuild and cache.exists():
        return pd.read_parquet(cache)
    q = build_questions(day)
    if q.empty:
        return q
    try:  # zapis atomowy; w piaskownicy (dane tylko do odczytu) po prostu pomijamy cache
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        q.to_parquet(tmp, index=False)
        os.replace(tmp, cache)
    except OSError:
        pass
    return q
