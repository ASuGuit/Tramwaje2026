"""Wczytywanie danych z collectora: etykiety, surowe snapshoty, rozkład GTFS."""
from __future__ import annotations

import datetime as dt
import os
import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config


def to_unix(s: pd.Series) -> pd.Series:
    """Datetime ze strefą → sekundy unix (niezależnie od rozdzielczości ns/us w pandas)."""
    return ((s.dt.tz_convert("UTC") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def available_days(kind: str = "labels") -> list[str]:
    """Dni, dla których są dane: kind = 'labels' lub 'rt'."""
    pattern = "*.parquet" if kind == "labels" else "*.csv.gz"
    return sorted(p.name[:10] for p in (config.DATA_DIR / kind).glob(pattern))


def parse_days(spec: str | None) -> list[str]:
    """'2026-11-25:2026-11-30' / '2026-11-25,2026-11-27' / None (= wszystkie dni z etykietami)."""
    days = available_days("labels")
    if not spec:
        return days
    if ":" in spec:
        a, b = spec.split(":")
        return [d for d in days if (not a or d >= a) and (not b or d <= b)]
    return [d for d in spec.split(",") if d in days]


def load_labels(day: str) -> pd.DataFrame:
    """Etykiety jednego dnia (dzień = doba kalendarzowa obserwacji), oczyszczone: bez linii nocnych,
    bez przystanku początkowego i bez artefaktów, z kierunkiem i celem kursu (direction_id, headsign)."""
    df = pd.read_parquet(config.DATA_DIR / "labels" / f"{day}.parquet")
    lo, hi = config.DELAY_RANGE_S
    df = df[(df["stop_sequence"] > 0) & df["delay_s"].between(lo, hi)
            & ~df["route_id"].map(config.is_night_route)].copy()
    if pd.api.types.is_datetime64_any_dtype(df["scheduled_ts"]):
        df["scheduled_ts"] = to_unix(df["scheduled_ts"])
        df["observed_ts"] = to_unix(df["observed_ts"])
    df["service_date"] = df["service_date"].astype(str)
    return add_trip_info(df)


def add_trip_info(df: pd.DataFrame) -> pd.DataFrame:
    """Dopisuje direction_id i headsign z rozkładu, w którego wersji etykieta powstała.
    Paczka dla studentów ma te kolumny już wpisane (ma tylko aktualny rozkład)."""
    if {"direction_id", "headsign"} <= set(df.columns):
        return df
    df["direction_id"], df["headsign"] = None, None
    for version, idx in df.groupby("gtfs_version").groups.items():
        info = trips(version).set_index("trip_id")[["direction_id", "headsign"]]
        df.loc[idx, ["direction_id", "headsign"]] = info.reindex(df.loc[idx, "trip_id"]).to_numpy()
    return df


def has_labels(day: str) -> bool:
    return (config.DATA_DIR / "labels" / f"{day}.parquet").exists()


def load_raw(day: str) -> pd.DataFrame | None:
    path = config.DATA_DIR / "rt" / f"{day}.csv.gz"
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"trip_id": str, "route_id": str, "vehicle_id": str},
                       usecols=["feed_ts", "trip_id", "route_id", "stop_sequence", "delay_s"])


# ---------------------------------------------------------------- GTFS

def gtfs_versions() -> list[str]:
    return sorted(p.stem for p in (config.DATA_DIR / "gtfs" / "zips").glob("*.zip"))


def gtfs_version_for(day: str) -> str:
    """Wersja rozkładu obowiązująca w dniu (najpóźniej opublikowana, która go obejmuje)."""
    d = day.replace("-", "")
    cands = [v for v in gtfs_versions() if v[:8] <= d <= v[9:17]]
    if not cands and gtfs_versions() and not (config.DATA_DIR / "rt").exists():
        return gtfs_versions()[-1]  # lokalna paczka studenta ma tylko aktualny rozkład: przystanki się nie zmieniają
    if not cands:
        raise FileNotFoundError(f"brak rozkładu GTFS dla {day} w {config.DATA_DIR / 'gtfs' / 'zips'}")
    return max(cands)


@lru_cache(maxsize=32)
def gtfs_table(version: str, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(config.DATA_DIR / "gtfs" / "zips" / f"{version}.zip") as z, z.open(f"{name}.txt") as f:
        return pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False)


@lru_cache(maxsize=8)
def tram_routes(version: str) -> tuple[str, ...]:
    r = gtfs_table(version, "routes")
    ids = r.loc[r["route_type"] == "0", "route_id"].tolist()
    return tuple(sorted(ids, key=lambda s: (len(s), s)))


@lru_cache(maxsize=8)
def trips(version: str) -> pd.DataFrame:
    t = gtfs_table(version, "trips")
    return t[["trip_id", "route_id", "service_id", "direction_id", "trip_headsign"]].rename(
        columns={"trip_headsign": "headsign"})


@lru_cache(maxsize=8)
def stops(version: str) -> pd.DataFrame:
    s = gtfs_table(version, "stops")[["stop_id", "stop_name", "stop_lat", "stop_lon"]].copy()
    s[["stop_lat", "stop_lon"]] = s[["stop_lat", "stop_lon"]].astype(float)
    return s


@lru_cache(maxsize=4)
def tram_stop_times(version: str) -> pd.DataFrame:
    """stop_times tylko dla tramwajów, z czasem w sekundach od północy."""
    tr = trips(version)
    tr = tr[tr["route_id"].isin(tram_routes(version))]
    st = gtfs_table(version, "stop_times")[["trip_id", "arrival_time", "stop_id", "stop_sequence"]]
    st = st[st["trip_id"].isin(set(tr["trip_id"]))].copy()
    st["stop_sequence"] = st["stop_sequence"].astype(int)
    hms = st["arrival_time"].str.split(":", expand=True).astype(int)
    st["sched_offset_s"] = hms[0] * 3600 + hms[1] * 60 + hms[2]
    return st.drop(columns="arrival_time").merge(tr, on="trip_id")


def services_on(day: str, version: str) -> set[str]:
    d = dt.date.fromisoformat(day)
    cal = gtfs_table(version, "calendar")
    wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][d.weekday()]
    key = d.strftime("%Y%m%d")
    on = set(cal[(cal[wd] == "1") & (cal["start_date"] <= key) & (cal["end_date"] >= key)]["service_id"])
    cd = gtfs_table(version, "calendar_dates")
    cd = cd[cd["date"] == key]
    on |= set(cd[cd["exception_type"] == "1"]["service_id"])
    on -= set(cd[cd["exception_type"] == "2"]["service_id"])
    return on


SCHEDULE_COLUMNS = ["service_date", "trip_id", "route_id", "direction_id", "headsign",
                    "stop_sequence", "stop_id", "stop_name", "stop_lat", "stop_lon", "scheduled_ts"]


def build_schedule(day: str) -> pd.DataFrame:
    """Rozkład dnia z GTFS: wszystkie przystanki (także początkowy) kursów linii DZIENNYCH tego dnia."""
    version = gtfs_version_for(day)
    st = tram_stop_times(version)
    st = st[st["service_id"].isin(services_on(day, version)) & ~st["route_id"].map(config.is_night_route)].copy()
    midnight = pd.Timestamp(day, tz=config.TZ)
    st["scheduled_ts"] = to_unix(midnight + pd.to_timedelta(st["sched_offset_s"], unit="s"))
    st["service_date"] = day
    st = st.merge(stops(version), on="stop_id", how="left")
    return st[SCHEDULE_COLUMNS].sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)


def schedule(day: str) -> pd.DataFrame:
    """Rozkład dnia z cache (data/schedule/). Jak pytania: raz zbudowany się nie zmienia,
    a paczka studenta ma tylko cache (bez starszych wersji GTFS). FileNotFoundError, gdy brak."""
    cache = config.DATA_DIR / "schedule" / f"{day}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    s = build_schedule(day)
    try:  # zapis atomowy; w piaskownicy (dane tylko do odczytu) po prostu pomijamy cache
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        s.to_parquet(tmp, index=False)
        os.replace(tmp, cache)
    except OSError:
        pass
    return s


def scheduled_arrivals(day: str, route_id: str | None = None, stop_id: str | None = None) -> pd.DataFrame:
    """Zaplanowane przyjazdy linii dziennych w danym dniu (bez przystanku początkowego)."""
    st = schedule(day)
    st = st[st["stop_sequence"] > 0]
    if route_id is not None:
        st = st[st["route_id"] == route_id]
    if stop_id is not None:
        st = st[st["stop_id"] == stop_id]
    return st.reset_index(drop=True)
