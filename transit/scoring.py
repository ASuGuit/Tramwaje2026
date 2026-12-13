"""Ocena jak w rankingu: przerwy w feedzie, kursy, które nie przyjechały, MAE dla każdego dnia.

Tego samego kodu używa sędzia (judge/judge.py) i lokalne `python -m transit.run` (tabela
„jak w rankingu”). Wejście: prognozy z pytaniami bez odpowiedzi (y_true = NaN,
evaluate.run(unanswered=True)). Zasady:

1. **Przerwa w feedzie.** Gdy przez `feed_gap_s` sekund w całej sieci nie ma żadnej obserwacji
   (także od pierwszego planowego kursu dnia do pierwszej obserwacji i od ostatniej obserwacji
   do ostatniego kursu), to okno jest przerwą. Pytania, których planowy przyjazd lub odpowiedź
   wypada w przerwie, nie liczą się do rankingu (brak danych to nie brak tramwaju).
2. **Kurs, który nie przyjechał** (`missing_trips = "next_tram"`). Pytanie o kurs, z którego nie
   ma ŻADNEJ obserwacji w ciągu dnia, dostaje odpowiedź „następny tramwaj”: przyjazd pierwszego
   tramwaju tej samej linii i kierunku na tym przystanku po planowym czasie; opóźnienie = ile
   pasażer czekał. Tylko gdy taki tramwaj przyjechał w ciągu `next_tram_max_wait_min` minut i
   w tym czasie feed działał; inaczej pytanie przepada jak dotąd. `missing_trips = "skip"`:
   takie pytania przepadają (zasada sprzed 13.12.2026).
3. **MAE dla każdego dnia.** Wynik zespołu (`razem`, a także każdy horyzont) to ŚREDNIA dziennych
   MAE, więc każdy dzień waży tyle samo (weekend ma mniej pytań). MAE wszystkich pytań naraz
   zostaje jako `MAE_all`; dzienne wyniki są w `dni`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, data, evaluate, questions

VERSION = "s1"


def defaults(cfg: dict | None = None) -> dict:
    cfg = {} if cfg is None else cfg
    cfg.setdefault("missing_trips", "next_tram")     # "next_tram" albo "skip"
    cfg.setdefault("feed_gap_s", 600)                # przerwa w feedzie: tyle sekund bez obserwacji w sieci
    cfg.setdefault("next_tram_max_wait_min", 60)     # najdłużej czekamy na następny tramwaj linii
    if cfg["missing_trips"] not in ("next_tram", "skip"):
        raise ValueError(f"missing_trips = {cfg['missing_trips']!r}: dozwolone 'next_tram' albo 'skip'")
    return cfg


def signature(cfg: dict) -> str:
    """Zmiana zasad oceny = ponowna ocena wszystkich (wchodzi do sygnatury sędziego)."""
    return f"{VERSION}|{cfg['missing_trips']}|{cfg['feed_gap_s']}|{cfg['next_tram_max_wait_min']}|daymean"


def _unix(s: pd.Series) -> pd.Series:
    return data.to_unix(s) if pd.api.types.is_datetime64_any_dtype(s) else s.astype("int64")


def _mtime(day: str) -> int:
    p = config.DATA_DIR / "labels" / f"{day}.parquet"
    return p.stat().st_mtime_ns if p.exists() else 0


@lru_cache(maxsize=64)
def _day(day: str, mtime: int, feed_gap_s: int, max_wait_s: int) -> tuple[np.ndarray, pd.DataFrame]:
    """(przerwy w feedzie [[od, do], ...], odpowiedzi „następny tramwaj” dla kursów bez obserwacji)."""
    empty = pd.DataFrame(columns=["qid", "next_y", "next_ts"])
    try:
        sched = data.schedule(day)
    except FileNotFoundError:
        return np.zeros((0, 2), dtype="int64"), empty
    if sched.empty or not mtime:
        return np.zeros((0, 2), dtype="int64"), empty
    s0, s1 = int(sched["scheduled_ts"].min()), int(sched["scheduled_ts"].max())

    raw = pd.read_parquet(config.DATA_DIR / "labels" / f"{day}.parquet", columns=["trip_id", "observed_ts"])
    obs_ts = np.sort(_unix(raw["observed_ts"]).to_numpy())
    pts = np.concatenate([[s0], obs_ts[(obs_ts > s0) & (obs_ts < s1)], [s1]])
    gap = np.diff(pts) > feed_gap_s
    outages = np.stack([pts[:-1][gap], pts[1:][gap]], axis=1).astype("int64")

    seen = set(raw["trip_id"].astype(str))                  # kurs z jakąkolwiek obserwacją jechał
    q = questions.questions(day)
    dead = q[~q["trip_id"].astype(str).isin(seen)]
    if dead.empty:
        return outages, empty
    lab = data.load_labels(day)                             # przyjazdy (oczyszczone)
    key = lambda df: (df["route_id"].astype(str) + "|" + df["direction_id"].astype(str) + "|"
                      + df["stop_id"].astype(str))
    arrivals = {k: np.sort(g.to_numpy()) for k, g in lab["observed_ts"].groupby(key(lab))}
    nxt = []
    for k, t in zip(key(dead), dead["scheduled_ts"].to_numpy()):
        a = arrivals.get(k)
        i = np.searchsorted(a, t) if a is not None else 0
        nxt.append(a[i] if a is not None and i < len(a) else -1)
    dead = dead.assign(next_ts=np.array(nxt, dtype="int64"))
    dead = dead[(dead["next_ts"] >= 0) & (dead["next_ts"] - dead["scheduled_ts"] <= max_wait_s)]
    # w czasie czekania feed musiał działać (inaczej mógł przyjechać tramwaj, którego nie widzieliśmy)
    ok = [not _overlaps(outages, a, b) for a, b in zip(dead["scheduled_ts"], dead["next_ts"])]
    dead = dead[ok]
    return outages, pd.DataFrame({"qid": dead["qid"].to_numpy(),
                                  "next_y": (dead["next_ts"] - dead["scheduled_ts"]).astype(float).to_numpy(),
                                  "next_ts": dead["next_ts"].to_numpy()})


def _overlaps(outages: np.ndarray, a: int, b: int) -> bool:
    return bool(len(outages)) and bool(((outages[:, 0] <= b) & (outages[:, 1] >= a)).any())


def _in_outage(outages: np.ndarray, ts: pd.Series) -> np.ndarray:
    t = ts.to_numpy(dtype="float64")
    if not len(outages):
        return np.zeros(len(t), dtype=bool)
    return ((outages[:, 0][None, :] <= t[:, None]) & (t[:, None] <= outages[:, 1][None, :])).any(axis=1)


def prepare(pred: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Prognozy do oceny: bez przerw w feedzie, z odpowiedziami „następny tramwaj”.
    Zwraca (prognozy z odpowiedzią, liczniki dla każdego dnia)."""
    defaults(cfg)
    if "qid" not in pred.columns:   # stare prognozy (bez pytań bez odpowiedzi)
        pred = pred.assign(qid=None)
    parts, counts = [], {}
    for day, p in pred.groupby("service_date", sort=True):
        outages, extra = _day(day, _mtime(day), int(cfg["feed_gap_s"]), int(cfg["next_tram_max_wait_min"]) * 60)
        p = p.copy()
        n_next = 0
        if cfg["missing_trips"] == "next_tram" and len(extra):
            m = p["y_true"].isna() & p["qid"].isin(extra["qid"])
            e = extra.set_index("qid")
            p.loc[m, "y_true"] = e.loc[p.loc[m, "qid"], "next_y"].to_numpy()
            p.loc[m, "answer_ts"] = e.loc[p.loc[m, "qid"], "next_ts"].to_numpy()
            p["next_tram"] = m
            n_next = int(m.sum())
        else:
            p["next_tram"] = False
        out = _in_outage(outages, p["scheduled_ts"]) | _in_outage(outages, p["answer_ts"].astype("float64"))
        answered = p["y_true"].notna()
        counts[day] = {"n": int((answered & ~out).sum()), "next_tram": int((p["next_tram"] & ~out).sum()),
                       "outage_excluded": int((answered & out).sum()),
                       "unanswered": int((~answered & ~out).sum()),
                       "outages": [[int(a), int(b)] for a, b in outages]}
        parts.append(p[answered & ~out])
    df = pd.concat(parts, ignore_index=True) if parts else pred.iloc[:0]
    return df, counts


def _clean(v):
    return None if v is None or pd.isna(v) else round(float(v), 4)


def summarize(df: pd.DataFrame) -> dict:
    """Metryki jak evaluate.summarize, ale MAE (każdego horyzontu i razem) = średnia dziennych MAE."""
    s = evaluate.summarize(df)
    out = {h: {k: _clean(v) for k, v in row.items()} for h, row in s.iterrows()}
    err = (df["y_pred"] - df["y_true"]).abs()
    labels = df["horizon_min"].map(lambda h: evaluate.HORIZON_BUCKETS.get(h, f"{h} min"))
    for h, e in list(err.groupby(labels)) + [("razem", err)]:
        days = e.groupby(df.loc[e.index, "service_date"]).mean()
        out[h]["MAE_all"] = out[h]["MAE"]
        out[h]["MAE"] = _clean(days.mean())
    by_day = err.groupby(df["service_date"])
    out["dni"] = {d: {"MAE": _clean(e.mean()), "n": int(len(e)),
                      "n_next_tram": int(df.loc[e.index, "next_tram"].sum())} for d, e in by_day}
    return out
