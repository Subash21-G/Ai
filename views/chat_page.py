"""AI Chat: the conversation, its input box and the saved chats."""

import streamlit as st

import ui_common as ui

EXAMPLES = ["un peru enna", "what time is it", "calculate 500 plus 200 and save the result",
            "what is machine learning"]


def submit():
    """Runs when a message is sent, before the page is redrawn."""
    value = st.session_state.prompt          # has .text and .files
    ui.send(value.text, value.files)


def sidebar():
    """New chat, clear, the two switches and the saved conversations."""
    with st.sidebar:
        st.button("New chat", icon=":material/add_comment:", on_click=ui.new_chat,
                  width="stretch", type="primary")
        # A popover makes clearing take a second click.
        with st.popover("Clear conversation", width="stretch",
                        disabled=not st.session_state.messages):
            st.write("This clears the screen and deletes the saved copy of this chat.")
            st.button("Yes, clear it", on_click=ui.clear_chat, key="confirm-clear")
        ui.flag_toggle("save_history", "Save chats on this computer",
                       "When on, messages are stored in data/memory.db (not encrypted).",
                       "chat-save")
        ui.flag_toggle("developer_mode", "Developer mode",
                       "Show the predicted intent, confidence and agent log.", "chat-developer")
        memory = ui.get_memory()
        if not memory:
            return
        with ui.guard("Listing saved chats"):
            chats = memory.list_chats()
            if chats:
                st.caption("Saved chats")
            for chat in chats[:15]:
                current = chat["chat_id"] == st.session_state.chat_id
                st.button(chat["title"][:34] or "(empty)", key=f"open-{chat['chat_id']}",
                          width="stretch", type="secondary" if current else "tertiary",
                          help=f"{chat['turns']} turns, last used {chat['last']}",
                          on_click=ui.open_chat, args=(chat["chat_id"],))


agent = None
with st.container(key="chat_column"):        # the CSS limits this container's width
    try:
        agent = ui.get_agent()
    except Exception as error:               # missing or damaged model or data
        st.error(f"G could not load its model: {type(error).__name__}: {error}")
        st.write("Restore an earlier version on the Model Training page, or run train.py.")
    if ui.get_memory() is None:
        st.warning(f"Memory is off: {st.session_state.memory_error}")

    if not st.session_state.messages:
        st.title("Vanakkam. Ask G.")
        st.write(f"Type in English or Tanglish. G by {ui.BRAND} runs entirely on this computer.")
        with st.container(horizontal=True):
            for example in EXAMPLES:
                st.button(example, on_click=ui.send, args=(example,), disabled=agent is None)
    for message in st.session_state.messages:
        ui.draw_message(message)

    if agent and agent.waiting_yes:          # G asks before deleting anything
        with st.container(horizontal=True):
            st.button("Yes, delete", type="primary", on_click=ui.send, args=("yes",))
            st.button("Cancel", on_click=ui.send, args=("no",))

# Outside a container, the chat box stays at the bottom of the window.
st.chat_input("Message G in English or Tanglish", key="prompt", on_submit=submit,
              accept_file=True, file_type=["txt", "csv"], max_upload_size=2,
              max_chars=1000, submit_mode="disable",      # no second message while G works
              disabled=agent is None)
sidebar()
