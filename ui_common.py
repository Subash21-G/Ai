"""Shared parts of G's web app (ARIVITHAI Technologies). app.py and views/ use this.

Nothing here decides what G answers or how it learns: that stays in agent.py,
brain.py, memory.py, tools.py, feedback.py and retrain.py. This file only keeps
the objects alive between clicks and draws them.

How Streamlit works, in one paragraph: every click runs the page's script again
from top to bottom. Anything that must survive a click lives in st.session_state
(one per browser tab), and anything expensive is kept by a cache.
"""

import re                              # recognises a few typed commands
import sqlite3                         # only to recognise database errors
import threading                       # retraining runs beside the page
import uuid                            # a random id for each conversation
from contextlib import contextmanager  # builds the "with ui.guard(...)" helper
from datetime import datetime
from pathlib import Path

import altair as alt                   # charts; installed together with Streamlit
import joblib                          # reads the saved model
import pandas as pd
import streamlit as st

import retrain                                   # retraining, versions, evaluation
from agent import Agent                          # plans and runs each request
from brain import Brain                          # intent prediction
from feedback import INTENT_NAME, LOW_CONFIDENCE, FeedbackStore, intent_responses
from main import HELP_TEXT, Chatbot
from memory import DB_FILE, Memory
from preprocess import DATA_FILE, load_data
from retrain import Workspace, fingerprint
from tools import FILES_DIR, ToolBox, ToolError, column_statistics

APP_NAME = "G AI Agent"
BRAND = "ARIVITHAI Technologies"
ASSETS = Path(__file__).parent / "assets"

# Choices you can change, with their starting values. Saving chats starts OFF.
FLAGS = {"developer_mode": False, "save_history": False, "review": True}

# How each tool is named on screen.
TOOL_NAMES = {"calculator": "Calculator", "date": "Date", "time": "Time", "notes": "Notes",
              "read_file": "Read file", "analyze": "CSV analysis", "memory": "Memory",
              "help": "Tool list", "chat": "Reply", "show": "Show result",
              "history": "Delete history", "unsupported": "No suitable tool"}
# Step status -> (icon, word). The word means colour is never the only signal.
STATUS = {"done": (":material/check_circle:", "done"),
          "failed": (":material/error:", "not done"),
          "needs": (":material/help:", "needs information"),
          "waiting": (":material/pause_circle:", "not run yet")}
AVATARS = {"user": ":material/person:", "assistant": str(ASSETS / "mark.svg")}

# A little CSS. Streamlit gives a container with key="x" the class "st-key-x",
# which is a safer thing to style than its internal class names.
STYLE = """
<style>
  [data-testid="stLogo"] { height: 2.6rem; max-width: 14rem; }
  [data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
  .st-key-chat_column { max-width: 48rem; margin: 0 auto; }
  /* Your messages sit on the right in a tinted bubble; G's stay plain. */
  [class*="st-key-user-msg-"] [data-testid="stChatMessage"] {
      flex-direction: row-reverse; margin-left: auto; width: fit-content; max-width: 85%;
      background: color-mix(in srgb, currentColor 7%, transparent);
      border-radius: 1.1rem; padding: 0.6rem 0.9rem;
  }
</style>
"""


# ================================================================ small helpers
def apply_style():
    """st.html with only a <style> block adds CSS without taking any space."""
    st.html(STYLE)


def is_dark():
    """st.context.theme.type is "light", "dark" or, on the first run, None."""
    return st.context.theme.type == "dark"


def draw_logo():
    """st.logo shows the brand at the top of the sidebar on every page."""
    logo = "logo_dark.svg" if is_dark() else "logo_light.svg"
    st.logo(str(ASSETS / logo), size="large", icon_image=str(ASSETS / "mark.svg"))


def when(iso_time):
    """Turn "2026-12-29T20:56:18" into "29 Dec 2026, 20:56"."""
    try:
        return datetime.fromisoformat(iso_time).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return "date unknown"


@contextmanager
def guard(what):
    """Show a readable message instead of a traceback when something goes wrong.

    Use as: with ui.guard("Loading notes"): ...
    """
    try:
        yield
    except sqlite3.Error as error:
        st.error(f"{what} failed: the database could not be used ({error}).",
                 icon=":material/database_off:")
    except FileNotFoundError as error:
        st.error(f"{what} failed: a file is missing ({error.filename or error}).",
                 icon=":material/draft:")
    except ToolError as error:
        st.error(str(error))
    except (OSError, ValueError, KeyError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as error:
        # A plain ValueError carries a message written for the user, such as "Type a value".
        text = str(error) if type(error) is ValueError else (
            f"{what} failed: {type(error).__name__}: {error}")
        st.error(text, icon=":material/error:")


# ================================================================ caches
# cache_resource keeps ONE object and shares it between all tabs: right for a model,
# which is only read. max_entries=1 drops the old model when a new one is loaded.
@st.cache_resource(max_entries=1, show_spinner="Loading G's model...")
def _read_model(path, code):
    """`code` is a fingerprint of the file, so a changed file is a new cache entry."""
    return joblib.load(path)


def load_model(path):
    """Passed to Brain as its loader, so the model is read from disk only once."""
    return _read_model(str(path), fingerprint(path))


def clear_model_cache():
    """Forget the cached model; used after retraining, rollback or "Reload"."""
    _read_model.clear()


# cache_data stores a COPY of returned data; the arguments are the cache key.
@st.cache_data(max_entries=2, show_spinner=False)
def _read_table(path, stamp):
    """`stamp` is the file's change time, so an edited file is read again."""
    return load_data(path)


def training_table():
    """The training data as a Pandas table."""
    return _read_table(str(DATA_FILE), DATA_FILE.stat().st_mtime_ns)


@st.cache_data(max_entries=2, show_spinner="Testing the active model on the test set...")
def _evaluate(model_code, data_code, test_code):
    """The three fingerprints are the cache key: any change means measuring again."""
    return retrain.detailed_evaluation(Workspace())


def evaluation():
    """Real scores of the active model on the independent test set."""
    space = Workspace()
    return _evaluate(fingerprint(space.model_file), fingerprint(space.data_file),
                     fingerprint(space.test_file))


# ================================================================ per-tab objects
def get_memory():
    """The database for this tab, or None if it cannot be opened."""
    if st.session_state.get("memory") is None:
        try:
            st.session_state.memory = Memory(DB_FILE)
            st.session_state.memory_error = None
        except (sqlite3.Error, OSError) as error:
            st.session_state.memory = None
            st.session_state.memory_error = str(error)
    return st.session_state.memory


def need_memory():
    """get_memory() for pages that cannot work without it; shows why if missing."""
    memory = get_memory()
    if memory is None:
        st.error(f"The database could not be opened ({st.session_state.memory_error}). "
                 f"Check the file {DB_FILE}.", icon=":material/database_off:")
    return memory


def flag(name):
    """Read one choice from session state, or from the database the first time."""
    flags = st.session_state.setdefault("flags", {})
    if name not in flags:
        memory = get_memory()
        stored = None
        if memory:
            try:
                stored = memory.get_setting(name)
            except sqlite3.Error:
                pass
        flags[name] = FLAGS[name] if stored is None else stored == "on"
    return flags[name]


def set_flag(name, value):
    """Change a choice now and remember it in the database."""
    st.session_state.setdefault("flags", {})[name] = value
    memory = get_memory()
    if memory:
        try:
            memory.set_setting(name, "on" if value else "off")
        except sqlite3.Error as error:
            st.toast(f"The choice could not be saved ({error}).")


def flag_toggle(name, label, help_text, key):
    """An on/off switch tied to one choice. on_change runs before the page redraws."""
    st.session_state[key] = flag(name)      # keep the switch in step with the choice
    st.toggle(label, key=key, help=help_text,
              on_change=lambda: set_flag(name, st.session_state[key]))


def start_state():
    """Create the values that hold this tab's conversation, once."""
    st.session_state.setdefault("messages", [])          # what is on screen
    st.session_state.setdefault("chat_id", uuid.uuid4().hex)
    st.session_state.setdefault("logs", [])              # the agent's step lines


def get_agent():
    """This tab's chatbot and agent. Built once; raises if the model cannot load."""
    start_state()
    if "agent" not in st.session_state:
        memory = get_memory()
        brain = Brain(memory=memory, loader=load_model)
        chatbot = Chatbot(brain, memory, folder=FILES_DIR)
        # The agent's log lines go into a list instead of the terminal.
        chatbot.agent = Agent(chatbot, output=st.session_state.logs.append)
        st.session_state.agent = chatbot.agent
    agent = st.session_state.agent
    agent.chatbot.chat_id = st.session_state.chat_id
    agent.chatbot.save_history = flag("save_history") and agent.memory is not None
    agent.feedback.review = flag("review")
    return agent


def get_tools():
    """Tools and files work even when the model cannot be loaded."""
    return ToolBox(get_memory(), FILES_DIR)


# ================================================================ conversation
def add_message(role, text, messages=None, **extra):
    """Append one message to the conversation on screen and return it.

    Reading st.session_state can stop this run if the user has clicked something
    else, so send() passes the list it already holds when a reply must not be lost.
    """
    message = {"id": uuid.uuid4().hex[:12], "role": role, "text": text,
               "rating": None, "feedback_ids": [], **extra}
    (st.session_state.messages if messages is None else messages).append(message)
    return message


def new_chat():
    """Start an empty conversation. A saved one stays in the database."""
    start_state()
    st.session_state.messages = []
    st.session_state.chat_id = uuid.uuid4().hex
    agent = st.session_state.get("agent")
    if agent:
        agent.reset()                    # forget "it", pending questions, etc.
        agent.chatbot.history.clear()


def clear_chat():
    """Erase the current conversation from the screen AND from the database."""
    memory = get_memory()
    if memory:
        try:
            memory.delete_chat(st.session_state.chat_id)
        except sqlite3.Error as error:
            st.toast(f"The saved copy could not be deleted ({error}).")
    new_chat()


def open_chat(chat_id):
    """Put a saved conversation back on screen and continue it."""
    memory = get_memory()
    if not memory:
        return
    new_chat()
    st.session_state.chat_id = chat_id
    agent = st.session_state.get("agent")
    try:
        for _, user_text, reply in memory.chat_messages(chat_id):
            add_message("user", user_text)
            add_message("assistant", reply)
            if agent:
                agent.chatbot.history.append((user_text, reply))
    except sqlite3.Error as error:
        st.toast(f"That conversation could not be opened ({error}).")


def _command_reply(agent, word):
    """Commands main.py handles in the terminal; None means an ordinary message."""
    if word == "help":
        return f"{HELP_TEXT}\n\n{agent.tools.run('help')}"
    if word in ("history on", "history off"):
        set_flag("save_history", word.endswith("on"))
        return f"Saving chats on this computer is now {word.split()[1]}."
    if word in ("history", "history saved"):
        return "This chat is shown above. Saved chats are listed in the sidebar."
    if word in ("logs on", "logs off"):
        set_flag("developer_mode", word.endswith("on"))
        return f"Developer mode is now {word.split()[1]}."
    if word in ("exit", "quit"):
        return "Close this browser tab to leave. To stop G, press Ctrl+C in its terminal."
    if re.fullmatch(r"retrain|model rollback(?: v\d{3})?", word):
        return "Please use the Model Training page for this: it shows the progress."
    return None


def send(text, files=()):
    """Handle one message: save any attached file, then ask the agent."""
    start_state()
    text = (text or "").strip()
    try:
        agent = get_agent()
    except Exception as error:               # model or data missing or damaged
        add_message("user", text or "(file)")
        add_message("assistant", f"G could not start: {type(error).__name__}: {error}")
        return

    # 1. Save the attached file (tools.py checks its type, size and content).
    saved = None
    for upload in files:
        try:
            saved = agent.tools.save_upload(upload.name, upload.getvalue())
        except (ToolError, OSError) as error:
            add_message("user", text or f"(tried to attach {upload.name})")
            add_message("assistant", f"I did not save that file. {error}")
            return
    if saved:
        agent.context["file"] = saved        # so "total price" means this file
    if not text and not saved:
        return
    add_message("user", text, file=saved)

    # A file with no question: describe what is in it.
    if not text:
        add_message("assistant", f"I saved {saved}. Here is what is in it. "
                                 "You can now ask, for example: total, average or maximum.",
                    analysis=saved)
        return

    word = text.lower().lstrip("/")
    if word == "clear":
        clear_chat()
        return
    reply = _command_reply(agent, word)
    if reply is not None:
        add_message("assistant", reply, code=word == "help")
        return

    # From here on, use plain variables only (see add_message).
    messages, logs = st.session_state.messages, st.session_state.logs
    logs.clear()
    try:
        is_command = agent.feedback.matches(text)     # "feedback ...", "model versions"
        reply, _ = agent.handle(text)
    except Exception as error:
        add_message("assistant", f"Sorry, something went wrong "
                                 f"({type(error).__name__}: {error}).", messages)
        return
    trace = [] if is_command else list(agent.trace)
    items = [] if is_command else list(agent.feedback.last)
    add_message("assistant", reply, messages, trace=trace, items=items, logs=list(logs),
                code="\n" in reply and (is_command or any(
                    step["action"] in ("read_file", "help") for step in trace)))


# ================================================================ drawing
def chart_color():
    """One hue for single-series charts, checked for both themes."""
    return "#00a3a8" if is_dark() else "#0090a0"


def value_chart(table, column, label=None, how="sum"):
    """Bars of one number column by a text column, or a line by row number."""
    if label:
        data = pd.DataFrame({"label": table[label].astype(str), "value": table[column]})
        data = data.dropna().groupby("label", as_index=False)["value"].agg(how)
        total = len(data)
        data = data.sort_values("value", ascending=False).head(12)
        word = "Total" if how == "sum" else "Average"
        st.caption(f"{word} {column} by {label}"
                   + (f" (12 largest of {total})" if total > 12 else ""))
        chart = alt.Chart(data).mark_bar(color=chart_color(), cornerRadiusEnd=4, size=18).encode(
            x=alt.X("value:Q", title=str(column)),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("label:N", title=str(label)),
                     alt.Tooltip("value:Q", title=str(column))],
        ).properties(height=alt.Step(30))
    else:
        data = pd.DataFrame({"row": range(1, len(table) + 1), "value": table[column]}).head(500)
        st.caption(f"{column} by row number" + (" (first 500 rows)" if len(table) > 500 else ""))
        chart = alt.Chart(data).mark_line(color=chart_color(), strokeWidth=2, point=len(data) <= 40
                                          ).encode(
            x=alt.X("row:Q", title="row", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("value:Q", title=str(column)), tooltip=["row", "value"])
    st.altair_chart(chart, width="stretch")


def statistics_table(table):
    """One row per number column, using the same maths as the analyze tool."""
    rows = []
    for column in table.select_dtypes("number").columns:
        found = column_statistics(table[column])
        if found:
            rows.append({"column": column, **found,
                         "empty cells": int(table[column].isna().sum())})
    return pd.DataFrame(rows)


def show_file(tools, name, key, detailed=False):
    """Show a TXT or CSV file from the files folder, with analysis for CSV."""
    with guard(f"Reading {name}"):
        path = tools.safe_path(name)
        if path.suffix.lower() == ".txt":
            content = path.read_text(encoding="utf-8-sig")
            st.code(content[:3000] or "(empty file)", language=None, wrap_lines=True)
            return
        table = pd.read_csv(path)
        st.caption(f"{len(table)} rows, {len(table.columns)} columns"
                   + (" (first 200 shown)" if len(table) > 200 else ""))
        st.dataframe(table.head(200), hide_index=True)
        statistics = statistics_table(table)
        if statistics.empty:
            st.info("This file has no number columns, so there is nothing to total or chart.")
            return
        st.dataframe(statistics, hide_index=True)
        numbers = list(statistics["column"])
        labels = list(table.select_dtypes(exclude="number").columns)
        label, how, column = (labels[0] if labels else None), "sum", numbers[0]
        if detailed:          # the tools page lets you choose what to draw
            one, two, three = st.columns(3)
            column = one.selectbox("Number column", numbers, key=f"{key}-column")
            if labels:
                label = two.selectbox("Group by", labels, key=f"{key}-label")
                how = three.segmented_control(
                    "Combine rows by", ["sum", "mean"], default="sum", key=f"{key}-how",
                    format_func={"sum": "Total", "mean": "Average"}.get) or "sum"
        value_chart(table, column, label, how)


def _draw_steps(message):
    """What G did for this answer: each tool, whether it worked and what it returned."""
    trace = message.get("trace") or []
    if trace and (len(trace) > 1 or trace[0]["action"] != "chat"):
        word = "step" if len(trace) == 1 else "steps"
        with st.expander(f"How G did this: {len(trace)} {word}", icon=":material/route:"):
            for number, step in enumerate(trace, start=1):
                icon, status = STATUS[step["status"]]
                st.markdown(f"{icon} **Step {number}: "
                            f"{TOOL_NAMES.get(step['action'], step['action'])}** ({status})")
                st.text(f"From: {step['text']}")
                st.code(step["output"], language=None, wrap_lines=True)
                if step["file"] and step["action"] == "analyze" and step["status"] == "done":
                    show_file(get_tools(), step["file"], f"trace-{message['id']}-{number}")


def _draw_developer(message):
    """Developer mode: the predicted intent, the confidence and the agent's log."""
    for step in message.get("trace") or []:
        with st.container(horizontal=True):
            st.badge(f"intent: {step['intent']}", color="primary")
            confidence = step["confidence"]
            if confidence is None:         # an exact dataset example has no model score
                st.badge("exact training example, no score", color="gray")
            else:
                st.badge(f"confidence: {confidence:.2f}",
                         color="green" if confidence >= LOW_CONFIDENCE else "orange")
            st.badge("chosen by the model" if step["by_model"] else "chosen by a rule",
                     color="gray")
    if message.get("logs"):
        with st.expander("Agent log", icon=":material/terminal:"):
            st.code("\n".join(message["logs"]), language=None, wrap_lines=True)


def _rate(message_id):
    """Runs when a thumb is clicked: store (or replace) the verdict as 'pending'."""
    message = next((m for m in st.session_state.messages if m["id"] == message_id), None)
    if not message:
        return
    value = st.session_state[f"thumbs-{message_id}"]        # 1 up, 0 down, None cleared
    try:
        agent = get_agent()
        store = agent.feedback.store
        earlier = [store.get(number) for number in message["feedback_ids"]]
        if any(item and item["status"] != "pending" for item in earlier):
            st.toast("That feedback has already been reviewed, so it was not changed.")
            return
        for item in filter(None, earlier):
            store.delete(item["id"])
        message["feedback_ids"], message["rating"] = [], value
        message["corrected"] = False
        if value is None:
            return
        for item in message["items"]:
            number, _ = agent.feedback.record(item, value == 1)
            message["feedback_ids"].append(number)
        st.toast("Saved for review on the Feedback Management page.",
                 icon=":material/rate_review:")
    except (sqlite3.Error, OSError, ValueError) as error:
        st.toast(f"Feedback could not be saved ({error}).")


def _draw_correction(message):
    """After a thumbs-down, let the user say what G should have done."""
    if message.get("corrected"):
        st.caption("Correction saved. An administrator must approve it before it is used.")
        return
    with st.expander("Tell G what it should have done", expanded=True):
        with guard("Saving the correction"):
            intents = sorted(intent_responses(training_table()))
            with st.form(f"fix-{message['id']}", border=False):
                items, step = message["items"], 0
                if len(items) > 1:
                    step = st.selectbox("Which step was wrong?", range(len(items)),
                                        format_func=lambda i: items[i]["question"])
                intent = st.selectbox("Correct intent", intents, index=None,
                                      placeholder="Choose one, or type a new name",
                                      accept_new_options=True)
                response = st.text_input("Reply (only needed for a new intent)")
                if st.form_submit_button("Save correction"):
                    if not intent or not re.fullmatch(INTENT_NAME, intent):
                        st.warning("Choose an intent. A new name uses small letters, "
                                   "numbers and _ (3 to 31 characters).")
                    else:
                        store = FeedbackStore(get_memory())
                        store.correct(message["feedback_ids"][step], intent,
                                      response.strip() or None)
                        message["corrected"] = True
                        st.rerun()


def draw_message(message):
    """One chat bubble with its file, steps, developer details and thumbs."""
    role = message["role"]
    with st.container(key=f"{role}-msg-{message['id']}"):
        with st.chat_message(role, avatar=AVATARS[role]):
            if message.get("file"):
                st.caption(f":material/attach_file: {message['file']}")
            if message["text"]:
                if message.get("code"):
                    st.code(message["text"], language=None, wrap_lines=True)
                else:
                    st.text(message["text"])      # st.text never reads Markdown or HTML
            if message.get("analysis"):
                show_file(get_tools(), message["analysis"], f"message-{message['id']}")
            _draw_steps(message)
            if flag("developer_mode"):
                _draw_developer(message)
            if message.get("items") and get_memory():
                # st.feedback draws thumbs; default= restores the choice after page changes.
                st.feedback("thumbs", key=f"thumbs-{message['id']}", default=message["rating"],
                            on_change=_rate, args=(message["id"],))
                if message["rating"] == 0 and message["feedback_ids"]:
                    _draw_correction(message)


def sidebar_footer():
    """Brand and active model at the bottom of the sidebar, on every page."""
    with st.sidebar:
        st.divider()
        with guard("Reading the model details"):
            info = retrain.active_model()
            st.caption(f"Active model: {info['version']}  \nTrained: {when(info['trained'])}")
            if info["changed"]:
                st.caption(":material/warning: The model file differs from the saved version.")
        st.caption(f"{BRAND}. Runs offline on this computer.")


# ================================================================ retraining job
class TrainingJob:
    """Runs one retrain on its own thread and remembers how far it has got.

    A click reruns the page script; a separate thread is not interrupted by that,
    so clicking around cannot leave a retrain half finished.
    """

    def __init__(self):
        self.thread = None
        self.fraction, self.text, self.lines = 0.0, "", []
        self.ok, self.message = None, ""

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.running:
            return False
        self.fraction, self.text, self.lines = 0.0, "Starting", []
        self.ok, self.message = None, ""
        self.thread = threading.Thread(target=self._run, name="g-retrain")
        self.thread.start()
        return True

    def _progress(self, fraction, text):
        self.fraction, self.text = fraction, text

    def _run(self):
        # No st.* calls here: this thread is not attached to any browser page.
        try:
            store = FeedbackStore(Memory(DB_FILE))
            self.ok, self.message = retrain.retrain(
                store, Workspace(), log=self.lines.append, progress=self._progress)
        except Exception as error:
            self.ok = False
            self.message = (f"Retraining failed ({type(error).__name__}: {error}). "
                            "Check the versions list to see which model is active.")
        self.fraction, self.text = 1.0, "Finished"


@st.cache_resource
def training_job():
    """One job object shared by all tabs."""
    return TrainingJob()
