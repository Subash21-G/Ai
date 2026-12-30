"""Feedback Management: an administrator corrects, approves or rejects examples."""

import re

import pandas as pd
import streamlit as st

import ui_common as ui
from feedback import INTENT_NAME, FeedbackStore, intent_responses
from preprocess import load_data
from retrain import Workspace


def review(store, item, train):
    """One waiting item with its correction fields and buttons."""
    number = item["id"]
    with st.expander(f"#{number}: {item['question']}"):
        score = "no score" if item["confidence"] is None else f"{item['confidence']:.2f}"
        st.text(f"Verdict: {item['verdict']}\nModel predicted: {item['predicted_intent']} "
                f"({score})\nG answered: {item['response']}")
        options = sorted(intent_responses(train))
        current = item["correct_intent"]
        if current and current not in options:
            options.append(current)
        intent = st.selectbox("Correct intent", options, key=f"intent-{number}",
                              index=options.index(current) if current else None,
                              accept_new_options=True, placeholder="Choose or type a new one")
        response = st.text_input("Reply (only for a new intent)", item["correct_response"] or "",
                                 key=f"response-{number}")
        with st.container(horizontal=True):
            if st.button("Approve", key=f"approve-{number}", type="primary"):
                if not intent or not re.fullmatch(INTENT_NAME, intent):
                    st.error("Choose an intent. New names use small letters, numbers and _.")
                else:
                    store.correct(number, intent, response.strip() or None)
                    test = load_data(Workspace().test_file)
                    ok, message = store.approve(number, train, test)   # checks duplicates etc.
                    if ok:
                        st.rerun()
                    st.error(message)
            if st.button("Reject", key=f"reject-{number}"):
                store.set_status(number, "rejected")
                st.rerun()
            if st.button("Delete", key=f"remove-{number}"):
                store.delete(number)
                st.rerun()


st.title("Feedback Management")
st.write("Only approved examples are used, and only when you start a retrain.")
memory = ui.need_memory()
if memory:
    with ui.guard("Loading feedback"):
        store, train = FeedbackStore(memory), ui.training_table()
        groups = {s: store.items(s) for s in ("pending", "approved", "rejected", "used")}
        tabs = st.tabs([f"{s.capitalize()} ({len(items)})" for s, items in groups.items()])
        for tab, (status, items) in zip(tabs, groups.items()):
            with tab:
                if not items:
                    st.info(f"Nothing is {status}.")
                elif status == "pending":
                    for item in items[:20]:
                        review(store, item, train)
                    if len(items) > 20:
                        st.caption(f"{len(items) - 20} more appear as you finish these.")
                else:
                    st.dataframe(pd.DataFrame(items)[
                        ["id", "question", "correct_intent", "verdict", "version"]],
                        hide_index=True)
                    if status == "approved":
                        chosen = st.selectbox("Move back to pending", [i["id"] for i in items],
                                              index=None)
                        if chosen and st.button("Move back"):
                            store.set_status(chosen, "pending")
                            st.rerun()
