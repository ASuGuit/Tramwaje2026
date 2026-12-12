"""Strumień zdarzeń w kolejności czasowej: start dnia, obserwacje, pytania i (później) odpowiedzi.

    for ev in replay(["2026-11-25", "2026-11-26"]):
        if isinstance(ev, DayStart):      ...  # model.start_day(ev.day)       (jeśli model ją ma)
        elif isinstance(ev, Observation): ...  # model.observe_one(ev.obs)     (jeśli model ją ma)
        elif isinstance(ev, Query):       ...  # model.predict_one(ev.x)
        else:                             ...  # model.learn_one(x_z_pytania, ev.y)

Zdarzenia:
  * DayStart: początek dnia, zawsze pierwsze zdarzenie okna: data i rozkład linii dziennych
    na ten dzień (kursy, przystanki, planowe godziny). Rozkład może się zmieniać z dnia na
    dzień: nowe kursy (trip_id są inne każdego dnia), linie, przystanki,
  * Observation: tramwaj minął przystanek (KAŻDY przyjazd linii dziennej, nie tylko te z pytań),
  * Query: pytanie o przyjazd z rozkładu, zadane horyzont minut przed planowym czasem,
  * Answer: faktyczne opóźnienie dla pytania, w chwili gdy tramwaj minął przystanek
    (od kilkunastu minut do 5 h po pytaniu, zawsze tego samego dnia).

Strumień jest podzielony na okna = dni (Europe/Warsaw). Linie nocne są wycięte, a żaden kurs
dzienny nie przechodzi przez północ, więc dzień jest zamknięty: pytania i odpowiedzi nie
przechodzą na następny dzień, a jedyne, co przechodzi, to obiekt modelu. replay(days) to
po prostu kolejne okna, więc ocena „wszystko naraz” i „okno po oknie, co noc” widzi
dokładnie te same zdarzenia w tej samej kolejności.
W jednej chwili kolejność: obserwacja → odpowiedź → pytanie.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterator
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, data, questions as qmod

TZ = ZoneInfo(config.TZ)

# pola pytania, które dostaje model (słownik x) + scheduled_dt i asked_dt
FEATURES = ["route_id", "direction_id", "headsign", "trip_id", "stop_id", "stop_name", "stop_sequence",
            "horizon_min"]
# pola obserwacji (słownik obs) + scheduled_dt i observed_dt
OBS_FIELDS = ["trip_id", "route_id", "direction_id", "headsign", "stop_id", "stop_name", "stop_sequence",
              "delay_s", "vehicle_id"]
META = ["asked_ts", "scheduled_ts", "horizon_min", "route_id", "stop_id", "stop_name", "trip_id", "service_date"]

_DAY, _OBS, _ANS, _QRY = -1, 0, 1, 2   # kolejność zdarzeń z tą samą chwilą


@dataclass(slots=True)
class DayStart:
    ts: int          # początek okna (północ, unix)
    day: dict        # data i rozkład dnia, patrz make_day()


@dataclass(slots=True)
class Observation:
    ts: int          # chwila, w której tramwaj minął przystanek (unix)
    obs: dict        # co się stało: kurs, przystanek, planowy czas, opóźnienie


@dataclass(slots=True)
class Query:
    qid: str
    ts: int          # chwila zadania pytania (unix)
    x: dict          # cechy dostępne w tej chwili
    meta: dict       # informacje do ewaluacji/wizualizacji (nie dla modelu)


@dataclass(slots=True)
class Answer:
    qid: str
    ts: int          # chwila, w której znamy odpowiedź
    y: float         # faktyczne opóźnienie [s]


def _dt(ts) -> dt.datetime:
    return dt.datetime.fromtimestamp(int(ts), TZ)


def _none(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def make_x(row: dict) -> dict:
    """Słownik cech pytania dla modelu."""
    x = {k: _none(row[k]) for k in FEATURES}
    x["scheduled_dt"] = _dt(row["scheduled_ts"])   # planowy przyjazd
    x["asked_dt"] = _dt(row["asked_ts"])           # chwila pytania
    return x


def make_obs(row: dict) -> dict:
    """Słownik obserwacji: tramwaj minął przystanek."""
    o = {k: _none(row[k]) for k in OBS_FIELDS}
    o["delay_s"] = float(o["delay_s"])
    o["scheduled_dt"] = _dt(row["scheduled_ts"])
    o["observed_dt"] = _dt(row["observed_ts"])
    return o


def make_day(day: str, sched: pd.DataFrame) -> dict:
    """Słownik dnia dla model.start_day(day): data i rozkład linii dziennych.

    {"date": date(2026, 12, 3), "weekday": 3,            # 0 = poniedziałek … 6 = niedziela
     "first_dt": datetime(… 4:06), "last_dt": datetime(… 23:47),   # pierwszy i ostatni kurs
     "routes": ["1", "3", …, "97"],
     "stops": {"207": {"stop_name": "Żegrze III", "lat": 52.39, "lon": 16.98}, …},
     "trips": {"1_5334159^N+": {"route_id": "13", "direction_id": "1", "headsign": "Starołęka",
                                "stops": [{"stop_sequence": 0, "stop_id": "161",
                                           "scheduled_dt": datetime(… 6:02)}, …]}, …}}
    """
    d = dt.date.fromisoformat(day)
    out = {"date": d, "weekday": d.weekday(), "first_dt": None, "last_dt": None,
           "routes": [], "stops": {}, "trips": {}}
    if sched.empty:
        return out
    out["first_dt"], out["last_dt"] = _dt(sched["scheduled_ts"].min()), _dt(sched["scheduled_ts"].max())
    out["routes"] = sorted(sched["route_id"].unique().tolist(), key=lambda r: (len(r), r))
    st = sched.drop_duplicates("stop_id")
    out["stops"] = {r["stop_id"]: {"stop_name": r["stop_name"], "lat": float(r["stop_lat"]), "lon": float(r["stop_lon"])}
                    for r in st.to_dict("records")}
    trips = out["trips"]
    for r in sched.sort_values(["trip_id", "stop_sequence"]).to_dict("records"):
        t = trips.get(r["trip_id"])
        if t is None:
            t = trips[r["trip_id"]] = {"route_id": r["route_id"], "direction_id": _none(r["direction_id"]),
                                       "headsign": _none(r["headsign"]), "stops": []}
        t["stops"].append({"stop_sequence": int(r["stop_sequence"]), "stop_id": r["stop_id"],
                           "scheduled_dt": _dt(r["scheduled_ts"])})
    return out


def day_bounds(day: str) -> tuple[int, int]:
    """[początek, koniec) doby kalendarzowej w Europe/Warsaw jako unix (uwzględnia zmianę czasu)."""
    d = dt.date.fromisoformat(day)
    start = dt.datetime.combine(d, dt.time(), TZ)
    end = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(), TZ)
    return int(start.timestamp()), int(end.timestamp())


def window_frames(day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabele zdarzeń dnia `day`: (pytania, odpowiedzi, obserwacje, rozkład dnia).

    * pytania: o przyjazdy tego dnia, zadane po pierwszym kursie (questions.py),
    * obserwacje: etykiety linii dziennych z tej doby (pliki labels/ są dzielone po dobie),
    * odpowiedzi: etykiety, które są przyjazdami z pytań, zawsze po pytaniu."""
    start, end = day_bounds(day)
    try:
        sched = data.schedule(day)
    except FileNotFoundError:
        sched = pd.DataFrame(columns=data.SCHEDULE_COLUMNS)
    q = qmod.questions(day)
    asked = q[(q["asked_ts"] >= start) & (q["asked_ts"] < end)]

    obs = data.load_labels(day) if data.has_labels(day) else pd.DataFrame(
        columns=OBS_FIELDS + ["service_date", "scheduled_ts", "observed_ts"])
    obs = obs[(obs["observed_ts"] >= start) & (obs["observed_ts"] < end)]

    key = ["service_date", "trip_id", "stop_sequence"]
    ans = asked[key + ["qid", "asked_ts"]].merge(obs[key + ["observed_ts", "delay_s"]], on=key)
    ans = ans[ans["observed_ts"] > ans["asked_ts"]]   # odpowiedź zawsze po pytaniu
    return asked, ans, obs, sched


def events_from_frames(asked: pd.DataFrame, ans: pd.DataFrame, obs: pd.DataFrame,
                       sched: pd.DataFrame, day: str) -> list:
    """Zdarzenia posortowane po (czas, rodzaj, id); pierwsze to zawsze DayStart."""
    start, _ = day_bounds(day)
    ev = [(start, _DAY, day, DayStart(start, make_day(day, sched)))]
    for r in obs.to_dict("records"):
        ev.append((int(r["observed_ts"]), _OBS, f'{r["trip_id"]}|{r["stop_sequence"]}',
                   Observation(int(r["observed_ts"]), make_obs(r))))
    for r in ans.to_dict("records"):
        ev.append((int(r["observed_ts"]), _ANS, r["qid"], Answer(r["qid"], int(r["observed_ts"]), float(r["delay_s"]))))
    for r in asked.to_dict("records"):
        ev.append((int(r["asked_ts"]), _QRY, r["qid"],
                   Query(r["qid"], int(r["asked_ts"]), make_x(r), {k: r[k] for k in META})))
    ev.sort(key=lambda e: e[:3])
    return [e[3] for e in ev]


def window_events(day: str) -> list[DayStart | Observation | Query | Answer]:
    """Wszystkie zdarzenia jednego dnia, w kolejności (pierwsze: DayStart)."""
    return events_from_frames(*window_frames(day), day)


def replay(days: list[str]) -> Iterator[DayStart | Observation | Query | Answer]:
    """Kolejne dni; każdy zaczyna się od DayStart."""
    for d in days:
        yield from window_events(d)


SAMPLE_PARTS = ("questions", "answers", "observations", "schedule")


def make_sample(day: str, out_dir, until_hour: int = 9) -> None:
    """(Prowadzący) Próbka do transit.check bez pobierania danych: początek dnia do `until_hour`."""
    from pathlib import Path
    asked, ans, obs, sched = window_frames(day)
    cut = int(dt.datetime.combine(dt.date.fromisoformat(day), dt.time(until_hour), TZ).timestamp())
    asked, ans, obs = asked[asked["asked_ts"] < cut], ans[ans["observed_ts"] < cut], obs[obs["observed_ts"] < cut]
    first = sched.groupby("trip_id")["scheduled_ts"].transform("min")
    sched = sched[first < cut]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in zip(SAMPLE_PARTS, (asked, ans, obs, sched)):
        df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "day.txt").write_text(day)
