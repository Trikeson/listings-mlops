from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Прогноз цены аренды", layout="wide")
st.title("Анализ прогнозов цены аренды")

folder = Path(__file__).resolve().parent / "examples"


def get_prices(label, key, example):
    file = st.file_uploader(label, type="csv", key=key)
    if file is None:
        st.caption("Пример на искусственно заданных объявлениях")

    try:
        df = pd.read_csv(file if file is not None else folder / example)
    except (ValueError, OSError):
        st.error("Не удалось прочитать CSV")
        return None

    if df.empty:
        st.warning("В файле нет строк")
        return None

    preferred = next((c for c in ("prediction", "price", "pred") if c in df), df.columns[0])
    col = st.selectbox("Столбец с прогнозом", df.columns,
                       index=df.columns.get_loc(preferred), key=key + "_col")
    p = pd.to_numeric(df[col], errors="coerce")
    p = p[np.isfinite(p)].reset_index(drop=True)
    if len(p) < len(df):
        st.warning(f"Пропущено строк без числового прогноза: {len(df) - len(p)}")
    if p.empty:
        st.warning("В выбранном столбце нет числовых прогнозов")
        return None
    return p


left, right = st.columns(2)
with left:
    base = get_prices("Базовая выборка (CSV)", "base", "baseline.csv")
with right:
    new = get_prices("Новая выборка (CSV)", "new", "new.csv")

samples = {}
if base is not None:
    samples["Базовая"] = base
if new is not None:
    samples["Новая"] = new
if not samples:
    st.stop()

st.subheader("Статистики")
for box, (name, p) in zip(st.columns(len(samples)), samples.items()):
    box.metric(f"{name}, объектов", len(p))

stat = pd.DataFrame({name: p.describe() for name, p in samples.items()}).T
stat = stat[["mean", "50%", "std", "min", "max"]]
stat.columns = ["Среднее", "Медиана", "Ст. откл.", "Минимум", "Максимум"]
st.dataframe(stat.round(2), width="stretch")

if base is not None and new is not None:
    diff = new.median() - base.median()
    st.write(f"Разница медиан (новая минус базовая): {diff:.2f}")

st.subheader("Распределение прогнозов")
edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=15)
hist = []
for name, p in samples.items():
    counts = np.histogram(p, bins=edges)[0]
    hist.append(pd.DataFrame({"start": edges[:-1], "end": edges[1:],
                              "share": counts / len(p), "sample": name}))

chart = alt.Chart(pd.concat(hist)).mark_bar(opacity=0.5).encode(
    x=alt.X("start:Q", bin="binned", title="Цена за ночь"),
    x2="end:Q",
    y=alt.Y("share:Q", stack=None, title="Доля объектов", axis=alt.Axis(format=".0%")),
    color=alt.Color("sample:N", title="Выборка"),
    tooltip=[alt.Tooltip("sample:N", title="Выборка"),
             alt.Tooltip("start:Q", title="От", format=".2f"),
             alt.Tooltip("end:Q", title="До", format=".2f"),
             alt.Tooltip("share:Q", title="Доля", format=".1%")],
)
st.altair_chart(chart, width="stretch")

st.subheader("Квантили прогнозов")
q = np.linspace(0, 1, 21)
tab = pd.DataFrame({name: p.quantile(q).values for name, p in samples.items()})
tab["Процентиль"] = (q * 100).round().astype(int)
st.line_chart(tab, x="Процентиль", y=list(samples), y_label="Цена за ночь")
