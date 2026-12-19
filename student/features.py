"""TU PRACUJESZ: cechy.

Model dostaje trzy rodzaje zdarzeń (szczegóły w README):

0. Początek dnia (start_day): data i rozkład linii dziennych na ten dzień (README: „Początek dnia”).

1. Obserwacja (observe_one): tramwaj minął przystanek. Przychodzi dla KAŻDEGO przyjazdu:

    {
      "trip_id": "1_5334629^N+", "route_id": "14", "direction_id": "1", "headsign": "Os. Sobieskiego",
      "stop_id": "93", "stop_name": "Rynek Łazarski", "stop_sequence": 4,
      "scheduled_dt": datetime(2026, 11, 26, 6, 0, tzinfo=Europe/Warsaw),   # planowy przyjazd
      "observed_dt":  datetime(2026, 11, 26, 6, 1, 12, tzinfo=Europe/Warsaw),  # kiedy minął przystanek
      "delay_s": 72.0, "vehicle_id": "619",
    }

2. Pytanie (predict_one, później learn_one z odpowiedzią): jakie będzie opóźnienie?

    {
      "route_id": "16", "direction_id": "0", "headsign": "Os. Sobieskiego",
      "trip_id": "1_5334629^N+",          # kurs (ten sam identyfikator co w obserwacjach)
      "stop_id": "1770", "stop_name": "Rondo Kaponiera", "stop_sequence": 20,
      "horizon_min": 60,                  # ile minut przed przyjazdem pada pytanie: 15, 30, 60, 180, 300
      "scheduled_dt": datetime(2026, 11, 26, 8, 13, tzinfo=Europe/Warsaw),  # planowy przyjazd
      "asked_dt":     datetime(2026, 11, 26, 7, 13, tzinfo=Europe/Warsaw),  # chwila pytania
    }

Zasady:
  * nie modyfikuj słowników x / obs w miejscu; zwracaj nowe,
  * używaj zwykłych funkcji i klas (def, class), nie lambd: model jest zapisywany (pickle) po każdym dniu,
  * cały stan trzymaj w obiekcie modelu (nie w zmiennych globalnych): między dniami przetrwa tylko model,
  * None oznacza "nie wiadomo": model liniowy nie przyjmie None, zamień go na liczbę i dodaj flagę.
"""
from river import compose, preprocessing, stats

MAX_AGE_S = 1800   # obserwacje starsze niż 30 min nie mówią już nic o "teraz"


class LiveState:
    """Bieżący stan sieci zebrany z obserwacji: jak bardzo spóźnione są TERAZ kursy i linie.

    To "pamięć" modelu o tym, co dzieje się na ulicach. Nie uczy się niczego (nie ma wag),
    tylko zapisuje ostatnie obserwacje. Przykład stanu po kilku obserwacjach:

        self.trip  = {"1_5334629^N+": (72.0, 1764136872.0, 4),     # kurs: 72 s spóźnienia na 4. przystanku
                      "1_5334701^N+": (-15.0, 1764136900.0, 11)}   # kurs: 15 s przed czasem na 11.
        self.route = {"14": (55.3, 1764136900.0),                  # linia 14: średnio ~55 s spóźnienia
                      "16": (130.8, 1764136895.0)}

    Słowniki rosną z liczbą kursów (~3,5 tys. na dzień), a start_day zaczyna je od nowa."""

    def __init__(self):
        self.trip: dict = {}    # trip_id -> (opóźnienie [s], czas obserwacji [unix], stop_sequence)
        self.route: dict = {}   # route_id -> (średnia krocząca opóźnienia [s], czas)

    def update(self, obs: dict) -> None:
        """Wywoływane dla KAŻDEJ obserwacji (tramwaj minął przystanek), w kolejności czasu."""
        t = obs["observed_dt"].timestamp()

        # Kurs: pamiętamy tylko ostatnią obserwację (nowsza nadpisuje starszą).
        self.trip[obs["trip_id"]] = (obs["delay_s"], t, obs["stop_sequence"])

        # Linia: średnia krocząca wykładnicza (EWMA): nowa = 0.9 * stara + 0.1 * obserwacja.
        # Reaguje na zmiany (korek, awaria), a pojedynczy dziwny pomiar jej nie rozwala.
        # Jeśli linia długo nie jeździła (przerwa w kursowaniu), zaczynamy liczyć od nowa.
        prev = self.route.get(obs["route_id"])
        if prev is None or t - prev[1] > MAX_AGE_S:
            self.route[obs["route_id"]] = (obs["delay_s"], t)
        else:
            self.route[obs["route_id"]] = (0.9 * prev[0] + 0.1 * obs["delay_s"], t)
        # TODO: średnie opóźnienie całej sieci, kierunku linii, okolicy przystanku, ...

    def features(self, x: dict) -> dict:
        """Stan sieci w chwili pytania x["asked_dt"] (tylko obserwacje sprzed pytania).

        Przykład wyniku dla pytania o kurs, który 10 min temu był 3 przystanki wcześniej:

            {"live_trip_delay_s": 72.0,          # ostatnio widziane opóźnienie tego kursu
             "live_trip_stops_to_go": 3,         # ile przystanków dalej jest przystanek z pytania
             "live_route_delay_s": 55.3}         # średnie bieżące opóźnienie linii

        None = "nie wiadomo": kurs jeszcze nie wyjechał (częste przy horyzoncie 3 h i 5 h)
        albo ostatnia obserwacja jest starsza niż MAX_AGE_S."""
        now = x["asked_dt"].timestamp()
        out = {}

        trip = self.trip.get(x["trip_id"])
        fresh = trip is not None and now - trip[1] <= MAX_AGE_S
        out["live_trip_delay_s"] = trip[0] if fresh else None
        out["live_trip_stops_to_go"] = x["stop_sequence"] - trip[2] if fresh else None

        route = self.route.get(x["route_id"])
        out["live_route_delay_s"] = route[0] if route is not None and now - route[1] <= MAX_AGE_S else None
        out["live_trip_age_min"] = (now - trip[1]) / 60 if fresh else None   # ile minut temu widziany
        return out


def day_type(d) -> int:
    """0 = dzień roboczy, 1 = sobota, 2 = niedziela."""
    return {5: 1, 6: 2}.get(d.weekday(), 0)


class History:
    """MEDIANA opóźnienia (linia, przystanek, godzina, typ dnia) ze WSZYSTKICH obserwacji, przez wszystkie dni."""

    def __init__(self):
        self.median: dict = {}

    def _key(self, route_id, stop_id, d) -> tuple:
        return route_id, stop_id, d.hour, day_type(d)

    def update(self, obs: dict) -> None:
        k = self._key(obs["route_id"], obs["stop_id"], obs["scheduled_dt"])
        self.median.setdefault(k, stats.Quantile(0.5)).update(obs["delay_s"])

    def features(self, x: dict) -> dict:
        q = self.median.get(self._key(x["route_id"], x["stop_id"], x["scheduled_dt"]))
        return {"hist_delay_s": q.get() if q is not None else None}


def numeric_features(x: dict) -> dict:
    """Cechy liczbowe w rozsądnej skali (minuty, godziny). Brak wartości → 0 + flaga.

    Dla przykładu z LiveState.features (pytanie z horyzontem 15 min) wynik to:

        {"horizon_h": 0.25,
         "live_trip_delay_min": 1.2,   "live_trip_delay_s_known": 1.0,
         "live_route_delay_min": 0.92, "live_route_delay_s_known": 1.0}

    a gdy kurs jeszcze nie wyjechał: live_trip_delay_min = 0.0, live_trip_delay_s_known = 0.0.
    Flaga pozwala modelowi odróżnić "0 min opóźnienia" od "nie wiadomo".

    Uwaga: SGD jest wrażliwe na skalę. preprocessing.StandardScaler na początku
    strumienia (kilka obserwacji, wariancja ~0) potrafi dać ogromne wartości
    i "wysadzić" model, dlatego tu skalujemy ręcznie."""
    # (live_trip_stops_to_go z LiveState nie jest tu jeszcze używane)
    out = {"horizon_h": x["horizon_min"] / 60}   # 0.25 … 5
    for k in ("live_trip_delay_s", "live_route_delay_s", "hist_delay_s"):
        known = x.get(k) is not None
        # w minutach; opóźnienia sięgają 60 min, a SGD rozbiega się przy dużych cechach:
        # przycinamy do -10 … 30 min (dłuższe opóźnienia i tak są rzadkie)
        out[k.replace("_s", "_min")] = min(max(x[k] / 60, -10.0), 30.0) if known else 0.0
        out[f"{k}_known"] = float(known)
    out["stop_seq"] = min(x["stop_sequence"], 60) / 10   # pozycja przystanku w kursie
    age = x.get("live_trip_age_min")
    out["live_trip_age_min"] = age if age is not None else 0.0
    # TODO: godzina i dzień tygodnia z x["scheduled_dt"]
    #       (np. sin/cos godziny, czy weekend, czy szczyt 7-9 / 15-18)
    # TODO: interakcja: bieżące opóźnienie kursu ma znaczenie przy 15 min, a przy 5 h mniej
    return out


def categorical_features(x: dict) -> dict:
    """Cechy kategoryczne (stringi) → kodowane one-hot.

    {"route_id": "14"} zamienia OneHotEncoder na {"route_id_14": 1}: każda linia dostaje
    własną wagę, czyli model uczy się "typowego" opóźnienia każdej linii osobno."""
    return {"route_id": x["route_id"]}
    # TODO: przystanek (stop_id), kierunek, linia+kierunek, ...


# def group_keys(x):
#     return {
#         "route_id": x["route_id"],
#         "stop_id": x["stop_id"],
#         "hour": x["scheduled_dt"].hour,
#     }


def build_features():
    """Transformator River: x (z cechami LiveState) → cechy dla modelu.

    `+` łączy wyniki obu gałęzi w jeden słownik, `|` to potok (wynik jednego kroku idzie do
    następnego). Model liniowy dostaje np.:

        {"horizon_h": 0.25, "live_trip_delay_min": 1.2, "live_trip_delay_s_known": 1.0,
         "live_route_delay_min": 0.92, "live_route_delay_s_known": 1.0, "route_id_14": 1}

    i liczy prognozę jako sumę waga × cecha (+ wyraz wolny)."""
    numeric = compose.FuncTransformer(numeric_features)
    categorical = compose.FuncTransformer(categorical_features) | preprocessing.OneHotEncoder()
    # history = compose.FuncTransformer(group_keys) | feature_extraction.TargetAgg(
    #     by = ["route_id", "stop_id", "hour"], how = stats.Mean()
    # )
    return numeric + categorical # + history
    # TODO: historyczna średnia opóźnienia dla grupy (silna cecha!), np.:
    #
    #   def group_keys(x):
    #       return {"route_id": x["route_id"], "stop_id": x["stop_id"], "hour": x["scheduled_dt"].hour}
    #   def seconds_to_minutes(x):
    #       return {k: v / 60 for k, v in x.items()}
    #
    #   history = (compose.FuncTransformer(group_keys)
    #              | feature_extraction.TargetAgg(by=["route_id", "stop_id", "hour"], how=stats.Mean())
    #              | compose.FuncTransformer(seconds_to_minutes))
    #   return numeric + categorical + history
    #
    # TargetAgg uczy się tylko na odpowiedziach do pytań (~10% przyjazdów). Obserwacje dają
    # WSZYSTKIE przyjazdy: taką średnią możesz liczyć sam w LiveState.update (10× więcej danych).
