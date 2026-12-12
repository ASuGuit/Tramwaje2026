"""TU PRACUJESZ: model.

build_model() zwraca obiekt z metodami:
  * start_day(day)    (opcjonalna) początek dnia: data i rozkład linii dziennych na ten dzień,
  * observe_one(obs)  (opcjonalna) tramwaj minął przystanek: każdy przyjazd, w kolejności czasu,
  * predict_one(x)    prognoza opóźnienia [s] dla pytania,
  * learn_one(x, y)   odpowiedź na wcześniejsze pytanie x: faktyczne opóźnienie y [s].
Klasyfikacja "spóźniony" (y > 180 s) jest liczona automatycznie z prognozy.

Uruchomienie:  python -m transit.run          (zgłoszenie: python -m transit.run --export)
"""
from river import linear_model, optim

from student.features import LiveState, build_features


def _key(x: dict) -> tuple:
    """Jednoznaczny identyfikator pytania: ten kurs, ten przystanek, ten horyzont."""
    return x["trip_id"], x["stop_sequence"], x["horizon_min"], x["scheduled_dt"]


class TramModel:
    """Stan sieci z obserwacji (LiveState) + regresja River na cechach.

    Jak to działa na przykładzie jednego przyjazdu (kurs linii 14, przystanek Rondo Kaponiera,
    planowo 8:13; pytanie z horyzontem 15 min pada o 7:58):

      7:40–7:58  observe_one(obs)  tramwaje mijają przystanki; LiveState zapisuje, że ten kurs
                                   ma 72 s spóźnienia, a linia 14 średnio 55 s
      7:58       predict_one(x)    cechy z LiveState + regresja → np. 80.0 (s)
      8:14       observe_one(obs)  tramwaj minął Rondo Kaponiera z opóźnieniem 95 s
      8:14       learn_one(x, 95)  regresja poprawia wagi o błąd 95 - 80 = 15 s,
                                   na cechach z 7:58 (zapamiętanych w self._asked)

    To samo pytanie pada też 30 min, 1 h, 3 h i 5 h wcześniej: wtedy kurs często jeszcze nie
    jedzie, live_trip_delay_s = None i model opiera się na linii i horyzoncie.

    Dzień kończy się po ostatnim kursie; następnego dnia start_day(day) zaczyna nowy. Obiekt
    modelu przechodzi na kolejny dzień (zapisany przez pickle), więc wagi regresji zostają,
    ale rozkład może być inny: nowe kursy (trip_id są inne każdego dnia), linie, przystanki."""

    def __init__(self):
        self.live = LiveState()
        # Regresja liczy w MINUTACH (cel y/60, prognoza ×60); dane i ranking są w sekundach.
        # SGD jest stabilne, gdy lr * ||x||^2 < 2: cechy do 30 min → lr 0.0005
        self.regressor = build_features() | linear_model.LinearRegression(optimizer=optim.SGD(0.0005))
        # TODO: ranking liczy MAE, a domyślna strata to błąd kwadratowy: spróbuj loss=optim.losses.Absolute()
        # TODO: porównaj inne optymalizatory (optim.Adam, optim.AdaGrad), learning rate, l2
        # TODO: (dla chętnych) tree.HoeffdingTreeRegressor, forest.ARFRegressor
        self._asked: dict = {}   # pytanie -> cechy LiveState z chwili pytania (do learn_one)

    def start_day(self, day: dict) -> None:
        """Początek dnia (przed pierwszym kursem). day = data + rozkład dnia, np.:

            {"date": date(2026, 12, 3), "weekday": 3, "routes": ["1", "3", …],
             "trips": {"1_5334159^N+": {"route_id": "13", "headsign": "Starołęka", "stops": [...]}}, …}

        Wczorajsze kursy już nie jeżdżą, a pytania bez odpowiedzi przepadły: czyścimy stan dnia.
        Wiedza z poprzednich dni zostaje w self.regressor."""
        self.live = LiveState()
        self._asked.clear()
        # TODO: rozkład dnia: np. ile kursów ma linia, ile przystanków ma kurs, kiedy jego start

    def observe_one(self, obs: dict) -> None:
        """Obserwacja (każdy przyjazd): tylko aktualizujemy stan sieci, regresja się tu nie uczy."""
        self.live.update(obs)

    def predict_one(self, x: dict) -> float:
        """Pytanie: prognoza opóźnienia [s]. {**x, **live} to x uzupełnione o cechy LiveState."""
        live = self.live.features(x)
        # Odpowiedź przyjdzie później, a do tego czasu stan sieci się zmieni (zobaczymy nawet
        # obserwację tego właśnie przyjazdu). Uczymy się więc na cechach z CHWILI PYTANIA:
        # zapamiętujemy tylko je (kilka liczb), resztę przyniesie x w learn_one.
        self._asked[_key(x)] = live
        return self.regressor.predict_one({**x, **live}) * 60   # minuty → sekundy

    def learn_one(self, x: dict, y: float) -> None:
        """Odpowiedź: faktyczne opóźnienie y [s] dla wcześniejszego pytania x (to samo x co w predict_one)."""
        live = self._asked.pop(_key(x), None)
        if live is None:   # pytanie sprzed startu modelu
            live = self.live.features(x)
        self.regressor.learn_one({**x, **live}, y / 60)          # sekundy → minuty


def build_model():
    return TramModel()
