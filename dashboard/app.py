"""Dashboard projektu: porównanie modeli, zapytania do modelu, eksploracja danych.

Uruchomienie (z katalogu tramwaje/):  streamlit run dashboard/app.py
"""
from __future__ import annotations

import datetime as dt
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # transit/ i student/ (potrzebne do wczytania modeli z pickle)

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from transit import config, daily, data, live, stream
from transit.evaluate import HORIZON_BUCKETS, summarize

st.set_page_config(page_title="Tramwaje Poznań: opóźnienia", page_icon="🚋", layout="wide")

# ---------------------------------------------------------------- kolory (paleta referencyjna, zwalidowana)
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
SERIES = (["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"] if DARK else
          ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"])
DIVERGING = ["#2a78d6", "#383835" if DARK else "#f0efec", "#e34948"]  # przed czasem ↔ 0 ↔ spóźniony
MUTED = "#898781"
HORIZON_ORDER = list(HORIZON_BUCKETS.values())


def series_scale(names: list[str]) -> alt.Scale:
    """Kolor przypisany do nazwy uruchomienia (stała kolejność), a nie do pozycji na wykresie."""
    every = all_runs()
    dom = [n for n in every if n in names]
    return alt.Scale(domain=dom, range=[SERIES[every.index(n) % len(SERIES)] for n in dom])


# ---------------------------------------------------------------- dane (z cache)

@st.cache_data(ttl=60)
def all_runs() -> list[str]:
    return sorted(p.parent.name for p in config.RESULTS_DIR.glob("*/predictions.parquet"))


@st.cache_data(ttl=60)
def load_run(name: str) -> pd.DataFrame:
    df = pd.read_parquet(config.RESULTS_DIR / name / "predictions.parquet")
    df["run"] = name
    df["horyzont"] = df["horizon_min"].map(HORIZON_BUCKETS)
    df["err"] = (df["y_pred"] - df["y_true"]).abs()
    df["answer_dt"] = pd.to_datetime(df["answer_ts"], unit="s", utc=True).dt.tz_convert(config.TZ)
    df["scheduled_dt"] = pd.to_datetime(df["scheduled_ts"], unit="s", utc=True).dt.tz_convert(config.TZ)
    return df


@st.cache_resource(ttl=3600)
def load_model(name: str):
    path = config.RESULTS_DIR / name / "model.pkl"
    return daily.loads(path.read_bytes()) if path.exists() else None


@st.cache_resource(ttl=30)
def live_context():
    return live.last_snapshot_ts()


@st.cache_data(ttl=600)
def labels(days: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat([data.load_labels(d) for d in days], ignore_index=True)


@st.cache_data(ttl=3600)
def gtfs_today() -> tuple[str, pd.DataFrame, pd.DataFrame]:
    day = dt.datetime.now(stream.TZ).date().isoformat()
    version = data.gtfs_version_for(day)
    st_ = data.tram_stop_times(version)
    st_ = st_[st_["stop_sequence"] > 0][["route_id", "stop_id", "stop_sequence", "direction_id", "headsign"]]  # bez pętli startowych
    return version, st_, data.stops(version)


def line_chart(df, x, y, color, x_title, y_title, height=320, x_sort=None):
    base = alt.Chart(df).encode(
        x=alt.X(x, title=x_title, sort=x_sort or "ascending", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(y, title=y_title),
        color=alt.Color(color, title=None, scale=series_scale(df[color.split(":")[0]].unique().tolist()),
                        legend=alt.Legend(orient="top")),
        tooltip=[color, alt.Tooltip(x, title=x_title), alt.Tooltip(y, title=y_title, format=".1f")],
    )
    return (base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True)).properties(height=height)


# ---------------------------------------------------------------- UI

st.title("🚋 Czy tramwaj przyjedzie na czas?")
tab_res, tab_ask, tab_data, tab_rank = st.tabs(["📊 Porównanie modeli", "❓ Zapytaj model", "🗺️ Dane",
                                                "🏆 Ranking"])

# ================================================================ 4. ranking konkursu
with tab_rank:
    page = ROOT / "competition" / "public" / "index.html"
    if page.exists():
        import streamlit.components.v1 as components
        components.html(page.read_text(encoding="utf-8"), height=900, scrolling=True)
    else:
        st.info("Konkurs nie jest uruchomiony (brak competition/public/index.html).")

# ================================================================ 1. porównanie modeli
with tab_res:
    runs = all_runs()
    if not runs:
        st.info("Brak wyników. Uruchom najpierw np.  `python -m transit.run --all-baselines`  i  `python -m transit.run`.")
    else:
        default = [r for r in runs if r == "student" or r in ("baseline_zero", "baseline_current_delay")] or runs[:3]
        c1, c2 = st.columns([3, 1])
        chosen = c1.multiselect("Modele", runs, default=default)
        threshold = c2.number_input("Próg „spóźniony” [s]", 30, 900, config.LATE_THRESHOLD_S, step=30)
        if chosen:
            df = pd.concat([load_run(r) for r in chosen], ignore_index=True)

            # tabela metryk
            rows = []
            for r in chosen:
                s = summarize(df[df["run"] == r], threshold=threshold)
                rows.append(s.assign(model=r).reset_index(names="horyzont"))
            summ = pd.concat(rows)
            k1, k2 = st.columns(2)
            k1.markdown("**MAE [s]**: średni błąd bezwzględny (mniej = lepiej)")
            k1.dataframe(summ.pivot(index="model", columns="horyzont", values="MAE").reindex(columns=HORIZON_ORDER + ["razem"])
                         .style.format("{:.1f}").highlight_min(axis=0, props="font-weight:bold"),
                         use_container_width=True)
            k2.markdown(f"**F1** klasy „spóźniony” (> {threshold} s) (więcej = lepiej)")
            k2.dataframe(summ.pivot(index="model", columns="horyzont", values="F1").reindex(columns=HORIZON_ORDER + ["razem"])
                         .style.format("{:.2f}").highlight_max(axis=0, props="font-weight:bold"),
                         use_container_width=True)

            # MAE wg horyzontu
            g1, g2 = st.columns(2)
            mae_h = summ[summ["horyzont"] != "razem"]
            with g1:
                st.markdown("**Błąd a horyzont prognozy**")
                st.altair_chart(line_chart(mae_h, "horyzont:N", "MAE:Q", "model:N", "horyzont", "MAE [s]",
                                           x_sort=HORIZON_ORDER), use_container_width=True)
            # MAE wg godziny doby
            with g2:
                st.markdown("**Błąd a godzina planowego przyjazdu**")
                by_hour = (df.assign(godzina=df["scheduled_dt"].dt.hour)
                           .groupby(["run", "godzina"], as_index=False)["err"].mean())
                st.altair_chart(line_chart(by_hour, "godzina:O", "err:Q", "run:N", "godzina", "MAE [s]"),
                                use_container_width=True)

            # MAE w czasie
            st.markdown("**Błąd w czasie** (średnia godzinowa wg chwili poznania odpowiedzi): czy model się uczy?")
            hsel = st.radio("Horyzont", ["wszystkie"] + HORIZON_ORDER, horizontal=True, key="h_time")
            d = df if hsel == "wszystkie" else df[df["horyzont"] == hsel]
            over_time = (d.assign(t=d["answer_dt"].dt.floor("h").dt.tz_localize(None))
                         .groupby(["run", "t"], as_index=False)["err"].mean())
            st.altair_chart(line_chart(over_time, "t:T", "err:Q", "run:N", "czas", "MAE [s]", height=280)
                            .encode(x=alt.X("t:T", title="czas", axis=alt.Axis(format="%d.%m %H:%M"))),
                            use_container_width=True)

            # prognoza vs rzeczywistość dla wybranego przystanku
            st.markdown("**Prognoza a rzeczywistość** na wybranym przystanku")
            f1, f2, f3, f4 = st.columns(4)
            m = f1.selectbox("Model", chosen)
            dm = df[df["run"] == m]
            route = f2.selectbox("Linia", sorted(dm["route_id"].unique(), key=lambda s: (len(s), s)))
            dr = dm[dm["route_id"] == route]
            stops_ = dr.groupby(["stop_id", "stop_name"]).size().sort_values(ascending=False).reset_index()
            stop_label = f3.selectbox("Przystanek", [f"{r.stop_name} ({r.stop_id})" for r in stops_.itertuples()])
            hz = f4.selectbox("Horyzont", HORIZON_ORDER, key="h_stop")
            sid = stop_label.rsplit("(", 1)[1].rstrip(")")
            ds = dr[(dr["stop_id"] == sid) & (dr["horyzont"] == hz)].copy()
            ds["t"] = ds["scheduled_dt"].dt.tz_localize(None)
            long = ds.melt(id_vars=["t"], value_vars=["y_true", "y_pred"], var_name="seria", value_name="opóźnienie")
            long["seria"] = long["seria"].map({"y_true": "rzeczywiste", "y_pred": "prognoza"})
            enc = dict(x=alt.X("t:T", title="planowy przyjazd", axis=alt.Axis(format="%d.%m %H:%M")),
                       y=alt.Y("opóźnienie:Q", title="opóźnienie [s]"),
                       color=alt.Color("seria:N", title=None, legend=alt.Legend(orient="top"),
                                       scale=alt.Scale(domain=["rzeczywiste", "prognoza"], range=SERIES[:2])),
                       tooltip=[alt.Tooltip("t:T", title="planowo", format="%d.%m %H:%M"), "seria:N",
                                alt.Tooltip("opóźnienie:Q", format=".0f")])
            rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
            pts = alt.Chart(long).mark_point(size=70, filled=True).encode(**enc)
            st.altair_chart((rule + pts).properties(height=300), use_container_width=True)
            st.caption(f"Przerywana linia: próg „spóźniony” ({threshold} s). {len(ds)} pytań.")

# ================================================================ 2. zapytaj model
with tab_ask:
    with_model = [r for r in all_runs() if (config.RESULTS_DIR / r / "model.pkl").exists()]
    if not with_model:
        st.info("Brak zapisanych modeli: uruchom `python -m transit.run`.")
    else:
        version, st_all, stops_df = gtfs_today()
        last_ts = live_context()
        now = int(time.time())
        if last_ts and now - last_ts < 300:
            st.success(f"Dane na żywo: ostatni snapshot {now - last_ts} s temu.")
        else:
            age = f"{(now - last_ts) / 3600:.1f} h temu" if last_ts else "brak"
            st.warning(f"Brak świeżych danych na żywo (ostatni snapshot: {age}). Model zna stan sieci tylko z obserwacji, które widział.")

        c1, c2, c3 = st.columns(3)
        run = c1.selectbox("Model", with_model, index=with_model.index("student") if "student" in with_model else 0)
        routes = sorted(st_all["route_id"].unique(), key=lambda s: (len(s), s))
        route = c2.selectbox("Linia", routes, key="ask_route")
        on_route = (st_all[st_all["route_id"] == route]
                    .groupby(["stop_id"], as_index=False).agg(seq=("stop_sequence", "median"),
                                                              kierunek=("headsign", "first"))
                    .merge(stops_df, on="stop_id").sort_values(["kierunek", "seq"]))
        stop_opts = {f"{r.stop_name} → {r.kierunek}": r.stop_id for r in on_route.itertuples()}
        stop_key = c3.selectbox("Przystanek (kierunek)", list(stop_opts), key="ask_stop")

        c4, c5, c6 = st.columns(3)
        now_dt = dt.datetime.now(stream.TZ)
        day = c4.date_input("Dzień", now_dt.date(), min_value=now_dt.date(), max_value=now_dt.date())
        hour = c5.time_input("Godzina", (now_dt + dt.timedelta(minutes=30)).time().replace(second=0, microsecond=0),
                             step=dt.timedelta(minutes=5))
        window = c6.slider("Okno ± [min]", 10, 90, 30, step=10)
        target = dt.datetime.combine(day, hour, tzinfo=stream.TZ)

        if target.timestamp() > now + max(config.HORIZONS_MIN) * 60:
            st.error(f"Pytamy maksymalnie {max(config.HORIZONS_MIN) // 60} h do przodu, w obrębie dnia.")
        else:
            qs = live.queries_for(route, stop_opts[stop_key], int(target.timestamp()), now_ts=now,
                                  window_min=window)
            if qs.empty:
                st.info("Brak zaplanowanych przyjazdów w tym oknie.")
            else:
                model = load_model(run)
                qs["prognoza_s"] = [float(model.predict_one(dict(x)) or 0.0) for x in qs["x"]]
                qs["planowo"] = pd.to_datetime(qs["scheduled_ts"], unit="s", utc=True).dt.tz_convert(config.TZ)
                qs["przewidywany przyjazd"] = qs["planowo"] + pd.to_timedelta(qs["prognoza_s"], unit="s")
                qs["status"] = qs["prognoza_s"].map(lambda s: "⚠️ spóźniony" if s > config.LATE_THRESHOLD_S
                                                     else "✅ na czas")
                show = qs[["planowo", "headsign", "horizon_min", "prognoza_s",
                           "przewidywany przyjazd", "status"]].rename(columns={
                    "headsign": "kierunek", "horizon_min": "za [min]",
                    "prognoza_s": "prognoza [s]"})
                st.dataframe(show.style.format({"planowo": lambda t: t.strftime("%H:%M"),
                                                "przewidywany przyjazd": lambda t: t.strftime("%H:%M:%S"),
                                                "prognoza [s]": "{:+.0f}"},
                                               na_rep="–"),
                             hide_index=True, use_container_width=True)
                with st.expander("Co dokładnie dostał model (x)?"):
                    st.json({k: str(v) for k, v in qs["x"].iloc[0].items()})
        info = json.loads((config.RESULTS_DIR / run / "run.json").read_text())
        st.caption(f"Model „{run}” ({info['model']}) uczony na dniach {info['days'][0]} … {info['days'][-1]}. "
                   f"Rozkład GTFS {version}.")

# ================================================================ 3. dane
with tab_data:
    days = data.available_days("labels")
    if not days:
        st.info("Brak etykiet w data/labels/.")
    else:
        sel = st.multiselect("Dni", days, default=days[-7:])
        if sel:
            lab = labels(tuple(sel))
            lab["godzina"] = pd.to_datetime(lab["scheduled_ts"], unit="s", utc=True).dt.tz_convert(config.TZ).dt.hour
            late = (lab["delay_s"] > config.LATE_THRESHOLD_S).mean()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Przyjazdów z etykietą", f"{len(lab):,}".replace(",", " "))
            m2.metric("Mediana opóźnienia", f"{lab['delay_s'].median():+.0f} s")
            m3.metric(f"Spóźnione > {config.LATE_THRESHOLD_S} s", f"{100 * late:.1f}%")
            m4.metric("Kursów", f"{lab['trip_id'].nunique():,}".replace(",", " "))

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Rozkład opóźnień** (przycięty do ±10 min)")
                h = lab["delay_s"].clip(-600, 600)
                hist = alt.Chart(pd.DataFrame({"d": h})).mark_bar(
                    color=SERIES[0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("d:Q", bin=alt.Bin(step=30), title="opóźnienie [s]"),
                    y=alt.Y("count():Q", title="liczba przyjazdów"),
                    tooltip=[alt.Tooltip("d:Q", bin=alt.Bin(step=30), title="opóźnienie [s]"),
                             alt.Tooltip("count():Q", title="przyjazdów")])
                st.altair_chart(hist.properties(height=300), use_container_width=True)
            with g2:
                st.markdown(f"**Odsetek spóźnionych (> {config.LATE_THRESHOLD_S} s) wg godziny**")
                byh = lab.groupby("godzina", as_index=False).agg(
                    spoznione=("delay_s", lambda s: 100 * (s > config.LATE_THRESHOLD_S).mean()), n=("delay_s", "size"))
                bars = alt.Chart(byh).mark_bar(color=SERIES[0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("godzina:O", title="godzina planowego przyjazdu"),
                    y=alt.Y("spoznione:Q", title="spóźnione [%]"),
                    tooltip=["godzina", alt.Tooltip("spoznione:Q", format=".1f", title="spóźnione [%]"),
                             alt.Tooltip("n:Q", title="przyjazdów")])
                st.altair_chart(bars.properties(height=300), use_container_width=True)

            st.markdown("**Średnie opóźnienie na przystankach** (niebieski: przed czasem, czerwony: spóźnienie)")
            by_stop = lab.groupby(["stop_id", "stop_name"], as_index=False).agg(
                delay=("delay_s", "mean"), n=("delay_s", "size"))
            by_stop = by_stop.merge(data.stops(data.gtfs_version_for(sel[-1]))[["stop_id", "stop_lat", "stop_lon"]],
                                    on="stop_id")
            lim = 180.0

            def colour(v: float) -> list[int]:
                t = max(-1.0, min(1.0, v / lim))
                a, b = (DIVERGING[1], DIVERGING[2]) if t >= 0 else (DIVERGING[1], DIVERGING[0])
                ca, cb = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
                return [round(x + (y - x) * abs(t)) for x, y in zip(ca, cb)] + [230]

            by_stop["color"] = by_stop["delay"].map(colour)
            by_stop["delay_txt"] = by_stop["delay"].map(lambda v: f"{v:+.0f} s")
            layer = pdk.Layer("ScatterplotLayer", by_stop, get_position="[stop_lon, stop_lat]",
                              get_fill_color="color", get_radius=90, radius_min_pixels=4, pickable=True,
                              stroked=True, get_line_color=[137, 135, 129], line_width_min_pixels=1)
            st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(
                latitude=52.405, longitude=16.92, zoom=12),
                map_provider="carto", map_style=pdk.map_styles.CARTO_DARK if DARK else pdk.map_styles.CARTO_LIGHT,
                tooltip={"text": "{stop_name}\nśrednio {delay_txt} ({n} przyjazdów)"}),
                use_container_width=True)
            st.caption(f"Skala kolorów nasyca się przy ±{lim:.0f} s.")
