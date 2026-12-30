"""Memory Management: facts, notes and saved chats in data/memory.db."""

import pandas as pd
import streamlit as st

import ui_common as ui
from memory import check_fact, check_note


def facts(memory):
    saved = memory.list_info()
    if saved:
        st.dataframe(pd.DataFrame(saved.items(), columns=["fact", "value"]), hide_index=True)
    else:
        st.info("No facts saved yet. Add one below, or tell G: remember my name is Sam")
    # A form sends all its fields together when its button is pressed.
    with st.form("fact", clear_on_submit=True):
        key = st.text_input("Fact", placeholder="favourite colour")
        value = st.text_input("Value", placeholder="blue")
        if st.form_submit_button("Save fact"):
            memory.save_info(*check_fact(key, value))
            st.rerun()
    if saved:
        chosen = st.selectbox("Delete a fact", list(saved), index=None)
        if chosen and st.button(f"Delete {chosen}"):
            memory.delete_info(chosen)
            st.rerun()


def notes(memory):
    for number, text in memory.list_notes():
        with st.expander(f"Note {number}"):
            changed = st.text_area("Text", text, key=f"note-{number}")
            with st.container(horizontal=True):
                if st.button("Save changes", key=f"save-{number}"):
                    memory.update_note(number, check_note(changed))
                    st.toast("Note saved.")
                if st.button("Delete note", key=f"delete-{number}"):
                    memory.delete_note(number)
                    st.rerun()
    with st.form("new-note", clear_on_submit=True):
        text = st.text_area("New note")
        if st.form_submit_button("Add note"):
            memory.add_note(check_note(text))
            st.rerun()


def chats(memory):
    saved = memory.list_chats()
    if not saved:
        st.info("No chats saved. Switch on 'Save chats on this computer' to keep them.")
        return
    st.dataframe(pd.DataFrame(saved)[["title", "turns", "last"]], hide_index=True)
    chosen = st.selectbox("Delete a chat", saved, index=None,
                          format_func=lambda c: f"{c['title'][:50]} ({c['last']})")
    if chosen and st.button("Delete this chat"):
        memory.delete_chat(chosen["chat_id"])
        st.rerun()


def everything(memory):
    st.warning("This permanently deletes all facts, notes, saved chats and feedback.")
    sure = st.checkbox("I understand this cannot be undone")
    if st.button("Delete everything", disabled=not sure):
        memory.clear_all()
        st.toast("Everything was deleted.")


st.title("Memory Management")
memory = ui.need_memory()
if memory:
    parts = {"Facts": facts, "Notes": notes, "Saved chats": chats, "Delete everything": everything}
    for tab, (name, draw) in zip(st.tabs(list(parts)), parts.items()):
        with tab, ui.guard(name):
            draw(memory)
