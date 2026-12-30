"""Model Training: retrain from approved feedback, or roll back."""

import pandas as pd
import streamlit as st

import retrain
import ui_common as ui
from feedback import FeedbackStore
from preprocess import load_data

job, space = ui.training_job(), retrain.Workspace()


@st.fragment(run_every=1 if job.running else None)
def progress():
    """A fragment redraws only itself; here once a second while training runs."""
    st.progress(job.fraction, text=job.text)
    st.code("\n".join(job.lines) or "Starting", language=None)
    if not job.running:
        ui.clear_model_cache()        # the next message loads the active model again
        st.rerun(scope="app")


st.title("Model Training")
memory = ui.need_memory()
with ui.guard("Reading the active model"):
    info = retrain.active_model(space)
    one, two = st.columns(2)
    one.metric("Active version", info["version"])
    two.metric("Trained", ui.when(info["trained"]))

st.subheader("Retrain")
if job.running:
    progress()
elif memory:
    if job.message:
        (st.success if job.ok else st.warning)(job.message)
        with st.expander("Training log"):
            st.code("\n".join(job.lines) or "(empty)", language=None)
    with ui.guard("Checking approved feedback"):
        store, notes = FeedbackStore(memory), []
        rows = retrain.new_rows(store, load_data(space.data_file), load_data(space.test_file),
                                notes.append)
        st.write(f"{len(rows)} approved examples are ready. The new model replaces the active "
                 "one only if it passes every check.")
        for note in notes:
            st.caption(note.strip())
        if st.button("Retrain model", type="primary", disabled=not rows):
            job.start()
            st.rerun()

st.subheader("Versions and rollback")
if "rollback_result" in st.session_state:        # left by the click below, shown once
    ok, message = st.session_state.pop("rollback_result")
    (st.success if ok else st.error)(message)
with ui.guard("Reading the versions"):
    registry = retrain.read_registry(space)
    if not registry["versions"]:
        st.info("No versions yet. The first retrain saves the current model as v001.")
    else:
        st.dataframe(pd.DataFrame([
            {"version": name, "active": name == registry["active"],
             "saved": ui.when(v["created"]), "note": v["note"],
             "test accuracy": v.get("metrics", {}).get("accuracy")}
            for name, v in sorted(registry["versions"].items())]), hide_index=True)
        target = st.selectbox("Version to restore", sorted(registry["versions"]), index=None)
        sure = st.checkbox("Replace the active model and training data with this version")
        if st.button("Roll back", disabled=not (target and sure and memory) or job.running):
            ok, message = retrain.rollback(FeedbackStore(memory), space, target)
            ui.clear_model_cache()
            st.session_state.rollback_result = (ok, message)
            st.rerun()               # redraw, so the version shown above is the new one
