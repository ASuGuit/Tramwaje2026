"""Ustawienia całego pipeline'u. Studenci nie muszą tu nic zmieniać."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("TRANSIT_DATA_DIR", ROOT / "data"))          # rt/, labels/, gtfs/zips/
RESULTS_DIR = Path(os.environ.get("TRANSIT_RESULTS_DIR", ROOT / "results"))  # wyniki uruchomień modeli
PUBLIC_DIR = Path(os.environ.get("TRANSIT_PUBLIC_DIR", ROOT / "competition" / "public"))  # strona rankingu
TZ = "Europe/Warsaw"

# Skąd studenci pobierają dane (python -m transit.download); paczkę buduje transit.pack na serwerze
DATA_URL = os.environ.get("TRANSIT_DATA_URL", "https://vps-f0fe9047.vps.ovh.net/dane/tramwaje-dane.zip")

# Dzień = linie dzienne od pierwszego do ostatniego kursu (ok. 4:00–23:50; żaden kurs nie przechodzi
# przez północ). Linie nocne (numery od 200: 201, 202, …) wycinamy, bo łączyłyby kolejne dni.
# Po ostatnim kursie dzień się kończy: pytania i odpowiedzi nie przechodzą na następny dzień.
NIGHT_ROUTE_MIN = 200


def is_night_route(route_id) -> bool:
    r = str(route_id)
    return r.isdigit() and int(r) >= NIGHT_ROUTE_MIN


# Z jakim wyprzedzeniem zadajemy pytania "jakie będzie opóźnienie?". Pytanie pada tylko w obrębie
# dnia: nie wcześniej niż pierwszy kurs tego dnia, więc np. pytania 5 h dotyczą przyjazdów od ~9:00.
HORIZONS_MIN = (15, 30, 60, 180, 300)

# Jaki ułamek PLANOWYCH przyjazdów (z rozkładu) zamieniamy w pytania (deterministycznie, po hashu).
# 0.1 ≈ 8 tys. przyjazdów → ~35 tys. pytań na dzień. Obserwacje (stream.Observation) dostają
# wszystkie przyjazdy, niezależnie od próbki.
SAMPLE_FRAC = 0.1

# Od ilu sekund opóźnienia uznajemy tramwaj za "spóźniony"
LATE_THRESHOLD_S = 180

# Etykiety spoza zakresu to artefakty feedu (np. pojazd przypisany do złego kursu)
DELAY_RANGE_S = (-600, 3600)

# Limit rozmiaru zapisanego stanu modelu (model.pkl) po każdej dobie
MAX_STATE_MB = 300
