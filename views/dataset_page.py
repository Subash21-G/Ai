"""Training Dataset: the examples G learned from. Read-only."""

import altair as alt
import streamlit as st

import ui_common as ui

st.title("Training Dataset")
st.write("New rows are added only by retraining with approved feedback.")
with ui.guard("Loading the training data"):
    data = ui.training_table()
    one, two = st.columns(2)
    one.metric("Rows", len(data))
    two.metric("Intents", data["intent"].nunique())
    intents = st.multiselect("Intents", sorted(data["intent"].dropna().unique()))
    words = st.text_input("Search the sentences")
    shown = data[data["intent"].isin(intents)] if intents else data
    if words:
        shown = shown[shown["text"].str.contains(words, case=False, regex=False, na=False)]
    st.caption(f"{len(shown)} rows shown")
    st.dataframe(shown, hide_index=True)
    st.download_button("Download these rows", shown.to_csv(index=False).encode("utf-8"),
                       "training_data.csv", "text/csv")
    counts = data["intent"].value_counts().rename_axis("intent").reset_index(name="rows")
    st.subheader("Examples per intent")
    st.altair_chart(alt.Chart(counts).mark_bar(
        color=ui.chart_color(), cornerRadiusEnd=4, size=14).encode(
        x="rows:Q", y=alt.Y("intent:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=["intent", "rows"]).properties(height=alt.Step(24)), width="stretch")
