# Czy tramwaj przyjedzie na czas? Uczenie strumieniowe z River

Przewidujemy opóźnienie tramwajów MPK Poznań na przystanku, od 15 min do 5 h naprzód,
modelem uczonym przyrostowo (online) w bibliotece [River](https://riverml.xyz).

**Ty piszesz tylko dwa pliki:** [`student/features.py`](student/features.py) i [`student/model.py`](student/model.py).
Cała reszta (zbieranie danych, etykiety, pytania, strumień, ewaluacja, dashboard) jest gotowa.

## Praca lokalna krok po kroku

### 0. Instalacja (raz)

```bash
git clone https://github.com/WitMar/Tramwaje2026.git && cd Tramwaje2026
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # Python 3.11+
git lfs install                                         # Git LFS, potrzebny do zgłoszeń (patrz niżej)
```

Jeśli `git lfs install` zgłasza „git: 'lfs' is not a git command”, doinstaluj Git LFS
(instrukcja w sekcji [Git LFS krok po kroku](#git-lfs-krok-po-kroku)).

### 1. Szybki test na próbce (od razu po sklonowaniu, kilka sekund)

```bash
python -m transit.check
```

W repozytorium jest mała próbka (`transit/sample/`, 3 godziny jednego dnia: ~7 tys. pytań
i ~15 tys. obserwacji), więc test działa bez pobierania czegokolwiek. `check` sprawdza to samo co serwer:

| Co | ✅ gdy |
|---|---|
| import i `build_model()` | model ma `predict_one` i `learn_one` (`observe_one` jest opcjonalna) |
| przebieg strumienia | brak wyjątków, wszystkie prognozy są skończonymi liczbami (bez NaN i inf) |
| zapis modelu | model da się zapisać i odczytać (pickle): **obowiązkowe**, serwer zapisuje model po każdym dniu |
| porównanie | tabela MAE Twojego modelu i modeli odniesienia **na tych samych pytaniach** |
| czas | szacowany pełny przebieg na serwerze mieści się w limicie 30 min |

Kod wyjścia 0 oznacza „gotowe do zgłoszenia”, 1 oznacza, że trzeba coś poprawić.
Wyniki na próbce są orientacyjne, bo to tylko kilka godzin danych.

### 2. Pełne dane (dokładnie te, na których liczony jest ranking publiczny)

```bash
python -m transit.download          # ~10–50 MB, odświeżane co noc; uruchom ponownie po nowe dni
python -m transit.check --full      # walidacja na wszystkich dniach
```

### 3. Eksperymenty

```bash
python -m transit.run --all-baselines        # modele odniesienia (raz)
python -m transit.run --name v1_godzina      # Twój model; nazwij wersję, żeby je porównać
python -m transit.run --name v2_targetagg --days 2026-11-25:2026-11-30   # szybciej: część dni
streamlit run dashboard/app.py               # porównanie wersji, błąd wg horyzontu i godziny, mapa
```

**Wynik lokalny = wynik na serwerze.** Serwer uruchamia dokładnie ten sam kod (`python -m transit.run`,
z Twoim `model.pkl`: `--init student/model.pkl`) na tych samych zdarzeniach i liczy wynik tak samo
([`transit/scoring.py`](transit/scoring.py)). `transit.run` wypisuje na końcu dwie tabele: MAE wszystkich
pytań z odpowiedzią i **„jak w rankingu”** (MAE każdego dnia i ich średnia, patrz „Jak liczony jest wynik”).
Porównuj z rankingiem tę drugą, na tych samych dniach: `--eval-from` = pierwszy dzień okna publicznego.

### 4. Zgłoszenie

```bash
git lfs install                               # raz na komputerze (Git LFS: https://git-lfs.com)
python -m transit.check --full
python -m transit.run --export                # model nauczony na wszystkich dniach → student/model.pkl
git add student/ && git commit -m "opis zmiany" && git push
```

Wynik pojawi się na **https://vps-f0fe9047.vps.ovh.net/** w ciągu kilku minut
(szczegóły w sekcji „Zgłaszanie rozwiązań” poniżej).

## Zadanie

Dla pytania *„tramwaj linii L ma być na przystanku S o godzinie T; jakie będzie opóźnienie?”*,
zadanego **15 min, 30 min, 1 h, 3 h lub 5 h** przed T, model zwraca opóźnienie w sekundach.
Z prognozy liczymy też klasyfikację *„spóźniony”* (> 180 s).

### Dzień

Zadanie dzieli się na **dni**. Liczą się wszystkie linie dzienne, które kursują danego dnia
(ok. 19–21 linii; linie nocne 201, 202 są wycięte). Jeżdżą mniej więcej od 4:00 (w niedzielę od 5:00)
do 23:50, a żaden kurs nie przechodzi przez północ. Każdy dzień jest zamknięty:

- pytania padają dopiero po pierwszym kursie dnia, więc pytania 5 h dotyczą przyjazdów od ok. 9:00,
- odpowiedź przychodzi tego samego dnia; pytania bez odpowiedzi przepadają po ostatnim kursie
  (w rankingu kurs, który w ogóle nie przyjechał, liczy się następnym tramwajem, patrz „Jak liczony jest wynik”),
- na następny dzień przechodzi **tylko obiekt modelu** (wszystko, czego się nauczył),
- rozkład może być **inny każdego dnia**: nowa wersja rozkładu co kilka dni, inne linie w weekend,
  linie zastępcze, a `trip_id` są nowe każdego dnia (wczorajszy kurs nigdy nie wróci).
  Wiedzę między dniami opieraj na przystanku, linii, kierunku i godzinie, nie na kursie.

### Jak działa strumień

```
czas (jeden dzień) ───────────────────────────────────────────────────────────────►
  Start  Obs  Obs  Query(x)  Obs  Obs  Obs  Answer(y)  Obs  Query(x)  Obs ...
    │               │                         ▲
    │               └── predict_one(x) ───────┘── learn_one(x, y)  (gdy tramwaj minie przystanek)
    └── start_day(day): data i rozkład dnia, przed pierwszym kursem
  Obs = observe_one(obs): KAŻDY tramwaj, który minął KAŻDY przystanek
```

Cztery rodzaje zdarzeń, w kolejności czasu, jak na żywo:

| zdarzenie | metoda modelu | ile na dzień (pon–pt) | co niesie |
|---|---|---|---|
| początek dnia | `start_day(day)` (opcjonalna) | 1 | data i rozkład linii dziennych na ten dzień |
| obserwacja | `observe_one(obs)` (opcjonalna) | ~78 tys. | tramwaj minął przystanek: kurs, przystanek, planowy i faktyczny czas, opóźnienie |
| pytanie | `predict_one(x)` | ~38 tys. | o przyjazd z rozkładu, 15 min … 5 h przed planowym czasem |
| odpowiedź | `learn_one(x, y)` | ~35 tys. | faktyczne opóźnienie dla wcześniejszego pytania |

W weekend kursów jest mniej (sobota ~70%, niedziela ~55% dnia roboczego).

**Pytania** to losowe (deterministycznie, po hashu) 10% planowych przyjazdów z rozkładu; każdy wylosowany
przyjazd dostaje pytanie z każdym horyzontem, w chwili *planowy przyjazd − horyzont*, o ile ta chwila
wypada po pierwszym kursie dnia. Na pytanie 5 h odpowiedź przychodzi po 5 h, a model w tym czasie widzi
dziesiątki tysięcy innych zdarzeń. Ok. 8% pytań nie dostaje odpowiedzi: zwykle przystanek pominięty
w danych (te nie liczą się do wyniku), czasem cały kurs, który nie przyjechał (w rankingu liczony
następnym tramwajem, patrz niżej). `learn_one` dostaje tylko prawdziwe odpowiedzi.

**Obserwacje** to jedyne źródło „bieżącego stanu sieci”: nikt nie poda Ci w `x`, jak bardzo spóźniony
jest teraz kurs czy linia. Szablon (`LiveState` w `features.py`) liczy ostatnie opóźnienie kursu i średnią
linii; reszta należy do Ciebie.

### Co dostaje model

Początek dnia `day` (`start_day`, raz na dzień, przed wszystkimi innymi zdarzeniami):

| pole | opis |
|---|---|
| `date`, `weekday` | data (`datetime.date`) i dzień tygodnia (0 = poniedziałek … 6 = niedziela) |
| `first_dt`, `last_dt` | pierwszy i ostatni kurs dnia według rozkładu |
| `routes` | linie kursujące tego dnia, np. `["1", "3", …, "97"]` |
| `stops` | `{stop_id: {"stop_name", "lat", "lon"}}`: przystanki dnia |
| `trips` | `{trip_id: {"route_id", "direction_id", "headsign", "stops": [{"stop_sequence", "stop_id", "scheduled_dt"}, …]}}`: wszystkie kursy dnia z planowymi godzinami na każdym przystanku |

Pytanie `x`:

| pole | opis |
|---|---|
| `route_id`, `direction_id`, `headsign` | linia, kierunek, cel kursu |
| `trip_id` | kurs (ten sam identyfikator co w obserwacjach) |
| `stop_id`, `stop_name`, `stop_sequence` | przystanek i jego numer w kursie |
| `scheduled_dt`, `asked_dt` | planowy przyjazd i chwila pytania (`datetime`, Europe/Warsaw) |
| `horizon_min` | ile minut przed przyjazdem pada pytanie (15, 30, 60, 180, 300) |

Obserwacja `obs`:

| pole | opis |
|---|---|
| `trip_id`, `route_id`, `direction_id`, `headsign` | kurs, linia, kierunek, cel |
| `stop_id`, `stop_name`, `stop_sequence` | przystanek, który tramwaj właśnie minął |
| `scheduled_dt`, `observed_dt` | planowy przyjazd i chwila, w której tramwaj minął przystanek |
| `delay_s` | opóźnienie na tym przystanku [s] |
| `vehicle_id` | numer pojazdu |

### Przydatne opcje

```bash
python -m transit.run --eval-from 2026-12-01   # metryki tylko od tej daty (model uczy się od początku):
                                               # symulacja rankingu prywatnego na „przyszłych” dniach
```

Wyniki: `results/<nazwa>/` (`summary.csv`, `predictions.parquet`, `model.pkl`, `state/` = stan po każdym dniu).
Jeden dzień na zapisanym stanie (to robi serwer): `python -m transit.daily --state results/<nazwa>/state --day RRRR-MM-DD`.
Nie zmieniaj `transit/config.py`: inne ustawienia dadzą inne pytania niż na serwerze.

### Pułapki

- **`None`**: model liniowy go nie przyjmie. Zamień na 0 i dodaj flagę.
- **Nie modyfikuj `x` ani `obs`** w miejscu. Używaj `def`/`class` zamiast `lambda`: model jest zapisywany
  (pickle) po każdym dniu, a model, którego nie da się zapisać, odpada.
- **Cechy z chwili pytania.** `learn_one(x, y)` przychodzi później niż `predict_one(x)`; do tego czasu
  zobaczysz już obserwację tego samego przyjazdu. Jeśli policzysz cechy „bieżącego stanu” dopiero
  w `learn_one`, model nauczy się podglądać odpowiedź. Szablon zapamiętuje cechy z `predict_one` (`TramModel._asked`).
- **Stan tylko w modelu.** Między dniami przetrwa wyłącznie obiekt modelu (pickle); zmienne globalne
  w module znikają (na serwerze każdy dzień to osobny proces).
- **Pamięć.** Słowniki po `trip_id` czyść w `start_day` (szablon tak robi): wczorajsze kursy nie wrócą,
  a słowniki rosnące bez końca w końcu przekroczą 2 GB albo limit 300 MB zapisanego modelu.
- **Nowe kategorie.** Nowa linia albo przystanek mogą pojawić się dowolnego dnia; model musi sobie
  z nimi poradzić (one-hot daje nowej kategorii wagę 0; w średnich grupowych wróć do średniej ogólnej).

## Zgłaszanie rozwiązań (ranking)

Zgłoszeniem jest **commit w gałęzi `main` Twojego repozytorium zespołu**: kod (`student/*.py`)
i nauczony model (`student/model.pkl` + `student/model.json`).

```bash
python -m transit.run --export                # zapisuje student/model.pkl i student/model.json
git add student/ && git commit -m "TargetAgg dla przystanku" && git push
```

**Co robi serwer z modelem.** Wczytuje `model.pkl` i dalej go uczy na kolejnych dniach, od dnia po
`trained_until` z `model.json`, dokładnie jak `python -m transit.run --init student/model.pkl`.
Bez `model.pkl` model startuje od zera (`build_model()`) od pierwszego dnia danych.
Model może być nauczony offline dowolnie (np. na wszystkich pobranych etykietach), byle się
wczytywał z `student/` i bibliotek z `requirements.txt`.

- Serwer sprawdza repozytoria co 5 minut i ocenia **tylko katalog `student/`**.
  Zmiany w innych plikach nie mają wpływu.
- Ocena odbywa się bez dostępu do internetu, z limitem 2 GB RAM, 1 CPU i 30 minut.
  Dostępne są tylko biblioteki z `requirements.txt`.
- Limit: **5 zgłoszeń na dobę**. Nieudane zgłoszenie nie psuje wyniku, bo liczy się ostatnie udane.
  Log błędu znajdziesz w rankingu („historia i logi”): komunikat i ślad wywołań (plik, linia, funkcja, np.
  `student/model.py:44  w predict_one()`), bez treści kodu, bo ranking jest publiczny.
- Najpierw sprawdź lokalnie: `python -m transit.run`. Jeśli działa u Ciebie, zadziała na serwerze.
- **Terminy:** zgłoszenia do **6 stycznia 2027, 23:59**. Ranking końcowy: ostatnie udane zgłoszenie
  sprzed terminu, które serwer dalej uczy i ocenia na dniach **7–13 stycznia 2027** (nikt ich nie widział
  w chwili oddania). Dopasowywanie się do rankingu publicznego nic nie da.
- **Ranking publiczny** liczony jest na ostatnich 7 dniach danych, tych samych dla wszystkich zespołów.
  Pod rankingiem jest tabela **wyników dziennych**: MAE i miejsce każdego zespołu w każdym dniu.

### Jak liczony jest wynik

Kod: [`transit/scoring.py`](transit/scoring.py), ten sam lokalnie i na serwerze.

1. **MAE każdego dnia osobno**, a wynik w rankingu to **średnia dziennych MAE** (każdy dzień waży tyle
   samo, choć w weekend pytań jest mniej). Tak samo dla każdego horyzontu.
2. **Kurs, który nie przyjechał.** Jeśli z kursu nie ma w danym dniu żadnej obserwacji, pytania o niego
   dostają odpowiedź z perspektywy pasażera: opóźnienie = czas do przyjazdu **następnego tramwaju tej
   samej linii i kierunku** na tym przystanku (najwyżej 60 min; jeśli w tym czasie nic nie przyjechało,
   pytanie się nie liczy). To ok. 1–5% pytań dziennie i zwykle 10–20 min czekania, więc mocno podnosi MAE.
   Model takiej odpowiedzi nie dostaje w `learn_one`; sygnałem jest brak obserwacji z linii.
3. **Przerwy w danych.** Jeśli przez co najmniej 10 min w całej sieci nie ma żadnej obserwacji (awaria
   feedu), przyjazdy z tego czasu nie liczą się do wyniku: brak danych to nie brak tramwaju.

Pytania o pojedynczy przystanek pominięty w danych (kurs jechał, ale tego przystanku nie zarejestrowano)
nadal się nie liczą.

### Git LFS krok po kroku

`student/model.pkl` zmienia się przy każdym zgłoszeniu i bywa duży, dlatego nie trzymamy go w zwykłym gicie,
tylko w [Git LFS](https://git-lfs.com) (Large File Storage). W repozytorium zostaje mały wskaźnik, a sam plik
leży w osobnym magazynie. Wszystko jest już ustawione w pliku `.gitattributes`:

```
student/*.pkl filter=lfs diff=lfs merge=lfs -text
```

**1. Instalacja (raz na komputerze)**

| System | Polecenie |
|---|---|
| Windows | Git for Windows ma LFS w zestawie. Jeśli go brak: `winget install GitHub.GitLFS` |
| macOS | `brew install git-lfs` |
| Ubuntu / Debian | `sudo apt install git-lfs` |

Potem, raz na komputerze, w dowolnym katalogu:

```bash
git lfs install          # odpowiedź: "Git LFS initialized."
```

**2. Zgłoszenie (za każdym razem)**: dokładnie jak zwykły commit, LFS działa sam:

```bash
python -m transit.run --export                # student/model.pkl + student/model.json
git add student/
git commit -m "opis zmiany"
git push                                      # wysyła też "Uploading LFS objects: 100% ..."
```

**3. Sprawdzenie, czy model poszedł przez LFS**

```bash
git lfs ls-files         # musi pokazać:  1a2b3c4d5e * student/model.pkl
```

Pusta lista oznacza, że model trafił do zwykłego gita (zwykle dlatego, że `git lfs install` nie było
wykonane przed `git add`). Naprawa:

```bash
git lfs install
git rm --cached student/model.pkl
git add student/model.pkl && git commit -m "model.pkl przez LFS" && git push
git lfs ls-files         # teraz powinno pokazać student/model.pkl
```

`python -m transit.check` też ostrzega, gdy coś jest nie tak z `model.pkl` (wskaźnik LFS zamiast modelu,
brak `model.json`, za duży plik).

**Dobre praktyki**
- Limit pliku: **200 MB**. Rozsądny model ma kilka MB. Jeśli Twój ma setki MB, zapewne trzymasz w nim
  za dużo (np. wszystkie pytania bez odpowiedzi).
- Darmowy limit LFS na GitHubie (miejsce i transfer na miesiąc) jest ograniczony, a każda wersja `model.pkl`
  zostaje w nim na stałe. Commituj model tylko przy zgłoszeniu, a nie po każdym eksperymencie.
- Po sklonowaniu repozytorium na innym komputerze bez Git LFS `student/model.pkl` będzie tekstowym
  wskaźnikiem (kilka linii `version https://git-lfs...`). Wtedy: `git lfs install && git lfs pull`.

## Struktura

```
student/     ← TU PRACUJESZ (tylko ten katalog jest oceniany)
transit/     infrastruktura: dane, pytania, strumień, ewaluacja, modele odniesienia, check, download
dashboard/   Streamlit: porównanie modeli, zapytaj model, mapa i statystyki danych
data/        po transit.download: questions/ (pytania), labels/ (etykiety), gtfs/zips/ (rozkład)
results/     wyniki Twoich uruchomień
```

Dane pochodzą z otwartych danych ZTM Poznań (GTFS i GTFS-Realtime), zbieranych przez serwer kursu co 10 s.

Parametry (horyzonty, próg spóźnienia, próbkowanie) są w [`transit/config.py`](transit/config.py).
