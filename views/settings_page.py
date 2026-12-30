"""Settings: your choices, the theme and where G keeps its files."""

import streamlit as st

import ui_common as ui
from brain import CONFIDENCE_THRESHOLD, MODEL_FILE
from memory import DB_FILE
from preprocess import DATA_FILE
from tools import FILES_DIR

st.title("Settings")
ui.flag_toggle("developer_mode", "Developer mode",
               "Show the predicted intent, confidence and agent log.", "set-developer")
ui.flag_toggle("save_history", "Save chats on this computer",
               "Stored in data/memory.db, not encrypted.", "set-save")
ui.flag_toggle("review", "Keep unsure questions for review",
               "They appear on the Feedback Management page.", "set-review")

st.subheader("Theme")
st.write("Open the menu at the top right of the window, choose Settings, then Light or Dark.")

st.subheader("Model")
st.write(f"G declines to answer below a confidence of {CONFIDENCE_THRESHOLD:.2f}.")
if st.button("Reload the model"):
    ui.clear_model_cache()
    st.session_state.pop("agent", None)      # built again with the next message
    st.toast("The model will be loaded again.")

st.subheader("Files")
st.code(f"Model:         {MODEL_FILE}\nTraining data: {DATA_FILE}\n"
        f"Memory:        {DB_FILE}\nYour files:    {FILES_DIR}", language=None)
