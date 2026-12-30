"""Model Performance: scores measured on the independent test set."""

import altair as alt
import pandas as pd
import streamlit as st

import retrain
import ui_common as ui

st.title("Model Performance")
with ui.guard("Measuring the model"):
    info, result = retrain.active_model(), ui.evaluation()
    st.write(f"Version {info['version']}, trained {ui.when(info['trained'])}. Measured on "
             f"{result['test_rows']} test sentences that are not used for training.")
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "f1": "F1-score"}
    for column, (key, label) in zip(st.columns(4), names.items()):
        column.metric(label, f"{result[key]:.1%}")
    st.caption("Precision, recall and F1 are averages over all intents.")
    if result["overlap"]:
        st.warning(f"{len(result['overlap'])} test sentences match a training sentence after "
                   "cleaning, so the scores may be slightly too high.")
    st.write(f"With the confidence limit, G answers {result['right']} correctly, "
             f"{result['wrong']} wrongly and declines {result['refused']}. It declines "
             f"{result['unsupported_rejected']} of {result['unsupported_total']} "
             "questions it has no answer for.")

    st.subheader("Confusion matrix")
    labels, dark = result["labels"], ui.is_dark()
    cells = pd.DataFrame([{"true": t, "predicted": p, "count": result["matrix"][i][j]}
                          for i, t in enumerate(labels) for j, p in enumerate(labels)])
    ramp = ["#14262b", "#13838a", "#8ee3e6"] if dark else ["#f1f7f7", "#3aa9ae", "#064a4f"]
    ink, strong = ("#e7eff0", "#0b1b1e") if dark else ("#16262b", "#ffffff")
    axis = alt.Axis(labelLimit=220)
    base = alt.Chart(cells).encode(
        x=alt.X("predicted:N", sort=labels, title="Model said",
                axis=alt.Axis(labelAngle=-90, labelLimit=220)),
        y=alt.Y("true:N", sort=labels, title="True intent", axis=axis),
        tooltip=["true", "predicted", "count"])
    squares = base.mark_rect().encode(
        color=alt.Color("count:Q", scale=alt.Scale(range=ramp), legend=None))
    numbers = base.transform_filter("datum.count > 0").mark_text().encode(
        text="count:Q", color=alt.condition(f"datum.count > {cells['count'].max() / 2}",
                                            alt.value(strong), alt.value(ink)))
    st.altair_chart((squares + numbers).properties(height=alt.Step(26)), width="stretch")

    st.subheader("Scores per intent")
    st.dataframe(pd.DataFrame(result["per_intent"]).round(3), hide_index=True)
    st.subheader(f"Mistakes ({len(result['mistakes'])})")
    st.dataframe(pd.DataFrame(result["mistakes"]), hide_index=True)
