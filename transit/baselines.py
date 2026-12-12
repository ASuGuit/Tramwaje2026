"""Modele odniesienia, z którymi porównujemy modele studentów.

    python -m transit.run --model baseline:zero
"""
from __future__ import annotations

from collections import defaultdict

from river import base, dummy, stats


class Constant(base.Regressor):
    """Zawsze ta sama prognoza (domyślnie 0 s = "przyjedzie punktualnie")."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def learn_one(self, x, y):
        pass

    def predict_one(self, x):
        return self.value


class CurrentDelay(base.Regressor):
    """"Będzie tak, jak jest teraz", liczone z obserwacji (observe_one):
    ostatnie opóźnienie tego kursu, jeśli widziany w ciągu `max_age_s`,
    w przeciwnym razie ostatnie opóźnienie linii, a gdy brak, 0."""

    def __init__(self, max_age_s: int = 1800):
        self.max_age_s = max_age_s
        self._trip: dict = {}    # trip_id -> (opóźnienie, czas obserwacji)
        self._route: dict = {}   # route_id -> (średnia krocząca opóźnienia, czas)

    def start_day(self, day):
        self._trip, self._route = {}, {}   # nowy dzień: wczorajsze kursy już nie jeżdżą

    def observe_one(self, obs):
        t = obs["observed_dt"].timestamp()
        self._trip[obs["trip_id"]] = (obs["delay_s"], t)
        prev = self._route.get(obs["route_id"])
        mean = obs["delay_s"] if prev is None or t - prev[1] > self.max_age_s else 0.9 * prev[0] + 0.1 * obs["delay_s"]
        self._route[obs["route_id"]] = (mean, t)

    def learn_one(self, x, y):
        pass

    def predict_one(self, x):
        now = x["asked_dt"].timestamp()
        for table, key in ((self._trip, x["trip_id"]), (self._route, x["route_id"])):
            v = table.get(key)
            if v is not None and now - v[1] <= self.max_age_s:
                return v[0]
        return 0.0


class GroupMean(base.Regressor):
    """Średnie dotychczasowe opóźnienie w grupie (np. linia + przystanek + godzina).
    Dla rzadkich grup średnia globalna."""

    def __init__(self, by: tuple[str, ...] = ("route_id", "stop_id", "hour"), min_count: int = 3):
        self.by = by
        self.min_count = min_count
        self._groups: dict = defaultdict(stats.Mean)
        self._global = stats.Mean()

    def _key(self, x):
        return tuple(x["scheduled_dt"].hour if k == "hour" else x[k] for k in self.by)

    def learn_one(self, x, y):
        self._groups[self._key(x)].update(y)
        self._global.update(y)

    def predict_one(self, x):
        g = self._groups.get(self._key(x))
        return g.get() if g is not None and g.n >= self.min_count else self._global.get()


BASELINES = {
    "zero": lambda: Constant(0.0),
    "mean": lambda: dummy.StatisticRegressor(stats.Mean()),
    "current_delay": CurrentDelay,
    "stop_hour_mean": lambda: GroupMean(("route_id", "stop_id", "hour")),
}
