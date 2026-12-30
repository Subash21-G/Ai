"""G's permanent memory: a small SQLite database stored in data/memory.db.

Three kinds of "memory" in this project:
    model training     models/intent_model.joblib: how to recognise intents. Changed
                       only by train.py. Chatting never changes it.
    temporary memory   the history list inside main.py. Gone when G is closed.
    permanent memory   this database. Stays on disk until you delete it.

Nothing personal is saved unless you ask ("remember ..."). The file is NOT
encrypted, so do not store passwords or bank details.
"""

import os                        # reads the G_DB_FILE setting (used to test on a copy)
import re                        # finds patterns such as "my name is ..." in a sentence
import sqlite3                   # SQLite database, built into Python
from contextlib import closing   # closes the database connection automatically
from pathlib import Path         # builds file paths

# The database file. It is created automatically the first time.
# Set G_DB_FILE to use a different one, for example a throwaway copy in tests.
DB_FILE = Path(os.environ.get("G_DB_FILE") or Path(__file__).parent / "data" / "memory.db")

# Limits for text typed into the forms of the web app.
MAX_VALUE = 200
MAX_NOTE = 500

# "IF NOT EXISTS" creates each table once and leaves existing data alone.
TABLES = [
    # One value per fact: key "name" -> value "Sam". PRIMARY KEY forbids two "name" rows.
    """CREATE TABLE IF NOT EXISTS user_info (
           key        TEXT PRIMARY KEY,
           value      TEXT NOT NULL,
           updated_at TEXT NOT NULL)""",
    # Free-form notes. SQLite numbers them 1, 2, 3... and never reuses a number.
    """CREATE TABLE IF NOT EXISTS notes (
           id         INTEGER PRIMARY KEY AUTOINCREMENT,
           content    TEXT NOT NULL,
           updated_at TEXT NOT NULL)""",
    # Conversation turns, filled only after the user switches saving on.
    # chat_id groups the turns of one web chat; it is empty for terminal chats.
    """CREATE TABLE IF NOT EXISTS history (
           id         INTEGER PRIMARY KEY AUTOINCREMENT,
           user_text  TEXT NOT NULL,
           reply      TEXT NOT NULL,
           created_at TEXT NOT NULL,
           chat_id    TEXT)""",
    # Your choices in the web app, such as developer mode.
    """CREATE TABLE IF NOT EXISTS settings (
           key   TEXT PRIMARY KEY,
           value TEXT NOT NULL)""",
    # Answers you marked, and questions G could not answer (used by feedback.py).
    """CREATE TABLE IF NOT EXISTS feedback (
           id               INTEGER PRIMARY KEY AUTOINCREMENT,
           created_at       TEXT NOT NULL,
           verdict          TEXT NOT NULL,
           question         TEXT NOT NULL,
           predicted_intent TEXT,
           confidence       REAL,
           response         TEXT,
           correct_intent   TEXT,
           correct_response TEXT,
           status           TEXT NOT NULL,
           version          TEXT)""",
]


class Memory:
    """All reading and writing of the database happens through this class."""

    def __init__(self, path=DB_FILE):
        """Create the folder, the file and the tables if they are missing."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for statement in TABLES:
            self._run(statement)
        self._upgrade()

    def _upgrade(self):
        """Add columns that a database made by an older G does not have yet."""
        rows, _, _ = self._run("PRAGMA table_info(history)")
        if "chat_id" not in [row[1] for row in rows]:
            try:
                self._run("ALTER TABLE history ADD COLUMN chat_id TEXT")
            except sqlite3.OperationalError as error:
                # Another window may have added it a moment ago; that is fine.
                if "duplicate column" not in str(error):
                    raise

    def _run(self, sql, params=()):
        """Run one SQL statement and return (rows, rows_changed, new_id).

        Values are passed in `params` and fill the ? marks. SQLite treats them as
        plain data, so text typed by a user can never run as an SQL command.
        """
        # closing() closes the file; "with connection" commits, or undoes on an error.
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            cursor = connection.execute(sql, params)
            return cursor.fetchall(), cursor.rowcount, cursor.lastrowid

    # ------------------------------------------------------------ user information
    def save_info(self, key, value):
        """Add a fact, or replace the value if the key already exists."""
        # ON CONFLICT turns the insert into an update when the key is already there.
        self._run("""INSERT INTO user_info (key, value, updated_at)
                     VALUES (?, ?, datetime('now', 'localtime'))
                     ON CONFLICT(key) DO UPDATE SET
                         value = excluded.value, updated_at = excluded.updated_at""",
                  (key, value))

    def get_info(self, key):
        """Return the saved value for a key, or None."""
        rows, _, _ = self._run("SELECT value FROM user_info WHERE key = ?", (key,))
        return rows[0][0] if rows else None

    def update_info(self, key, value):
        """Change an existing fact. Return False if there was nothing to change."""
        _, changed, _ = self._run(
            """UPDATE user_info SET value = ?, updated_at = datetime('now', 'localtime')
               WHERE key = ?""", (value, key))
        return changed > 0

    def delete_info(self, key):
        """Remove one fact. Return False if it did not exist."""
        _, changed, _ = self._run("DELETE FROM user_info WHERE key = ?", (key,))
        return changed > 0

    def list_info(self):
        """Return every fact as a dictionary, in alphabetical order."""
        rows, _, _ = self._run("SELECT key, value FROM user_info ORDER BY key")
        return dict(rows)

    # ------------------------------------------------------------ notes
    def add_note(self, content):
        """Store a new note and return its number."""
        _, _, new_id = self._run(
            """INSERT INTO notes (content, updated_at)
               VALUES (?, datetime('now', 'localtime'))""", (content,))
        return new_id

    def get_note(self, note_id):
        """Return the text of one note, or None."""
        rows, _, _ = self._run("SELECT content FROM notes WHERE id = ?", (note_id,))
        return rows[0][0] if rows else None

    def update_note(self, note_id, content):
        """Rewrite a note. Return False if that number does not exist."""
        _, changed, _ = self._run(
            """UPDATE notes SET content = ?, updated_at = datetime('now', 'localtime')
               WHERE id = ?""", (content, note_id))
        return changed > 0

    def delete_note(self, note_id):
        """Remove one note. Return False if it did not exist."""
        _, changed, _ = self._run("DELETE FROM notes WHERE id = ?", (note_id,))
        return changed > 0

    def list_notes(self):
        """Return every note as (number, text), oldest first."""
        rows, _, _ = self._run("SELECT id, content FROM notes ORDER BY id")
        return rows

    # ------------------------------------------------------------ history
    def add_history(self, user_text, reply, chat_id=None):
        """Store one conversation turn."""
        self._run("""INSERT INTO history (user_text, reply, created_at, chat_id)
                     VALUES (?, ?, datetime('now', 'localtime'), ?)""",
                  (user_text, reply, chat_id))

    def list_history(self, limit=20):
        """Return the latest turns, oldest of them first."""
        # DESC with LIMIT picks the newest rows; [::-1] puts them back in time order.
        rows, _, _ = self._run(
            "SELECT created_at, user_text, reply FROM history ORDER BY id DESC LIMIT ?",
            (limit,))
        return rows[::-1]

    def delete_history(self):
        """Remove all saved conversation turns."""
        self._run("DELETE FROM history")

    def list_chats(self):
        """Saved conversations, newest first: id, first message, turns and last time."""
        rows, _, _ = self._run(
            """SELECT COALESCE(h.chat_id, ''),
                      (SELECT f.user_text FROM history f
                        WHERE COALESCE(f.chat_id, '') = COALESCE(h.chat_id, '')
                        ORDER BY f.id LIMIT 1),
                      COUNT(*), MAX(h.created_at)
                 FROM history h
                GROUP BY COALESCE(h.chat_id, '')
                ORDER BY MAX(h.id) DESC""")
        return [dict(zip(("chat_id", "title", "turns", "last"), row)) for row in rows]

    def chat_messages(self, chat_id):
        """The turns of one saved conversation, oldest first."""
        rows, _, _ = self._run(
            """SELECT created_at, user_text, reply FROM history
                WHERE COALESCE(chat_id, '') = ? ORDER BY id""", (chat_id,))
        return rows

    def delete_chat(self, chat_id):
        """Remove one saved conversation and return how many turns it had."""
        _, changed, _ = self._run(
            "DELETE FROM history WHERE COALESCE(chat_id, '') = ?", (chat_id,))
        return changed

    # ------------------------------------------------------------ app settings
    def get_setting(self, key, default=None):
        """Return a saved setting, or the default."""
        rows, _, _ = self._run("SELECT value FROM settings WHERE key = ?", (key,))
        return rows[0][0] if rows else default

    def set_setting(self, key, value):
        """Save one setting."""
        self._run("""INSERT INTO settings (key, value) VALUES (?, ?)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value""", (key, value))

    # ------------------------------------------------------------ everything
    def clear_all(self):
        """Delete every fact, note, saved turn and feedback item."""
        # Table names cannot be ? parameters; these are fixed here, never typed by a user.
        for table in ("user_info", "notes", "history", "feedback"):
            self._run(f"DELETE FROM {table}")

    def summary(self):
        """Describe everything saved, for "what do you know about me"."""
        lines = [f"  {key}: {value}" for key, value in self.list_info().items()]
        lines += [f"  note {number}: {text}" for number, text in self.list_notes()]
        if not lines:
            return "I don't have anything saved about you yet."
        return "Here is what I have saved:\n" + "\n".join(lines)


# ================================================================ understanding commands
# Words that start a request to save, followed by the thing to save.
SAVE_START = (r"(?:please |can you |could you |i want you to )?"
              r"(?:remember|memorize|memorise|keep in mind|keep this in memory|note down|"
              r"note|make a note|don't forget|dont forget|store this information|store|"
              r"save a note|save this|save that|save|add a note|add note)\b"
              r"(?: that| this| for me)*\s*:?\s*(?P<content>.*)")
# "my name is Priya, remember it"
SAVE_END = r"(?P<content>.+?),? (?:please )?remember (?:it|this|that)"
# Tanglish: "... nyabagam vechuko", "... save pannu"
SAVE_TANGLISH = (r"(?P<content>.*?)\s*\b(?:(?:nyabagam|gnabagam) v[ae]\w*|"
                 r"(?:remember|save|note) pann\w*)")
DELETE_VERB = r"(?:please )?(?:forget|delete|remove|erase)"
UPDATE_VERB = r"(?:please )?(?:update|change|edit)"
NOTE_NUMBER = r"note(?: number)? ?#?(?P<id>\d{1,9})"
KEY = r"(?P<key>[a-z ]{2,30}?)"          # a short name such as "favourite colour"


def match(pattern, text):
    """Does the WHOLE sentence fit the pattern, ignoring capitals?"""
    return re.fullmatch(pattern, text, re.IGNORECASE)


def tidy(text):
    """Normalise spaces and apostrophes but keep capitals and numbers."""
    text = re.sub(r"\s+", " ", text.replace("\u2019", "'")).strip()
    return text.rstrip(" .!?")


def key_name(words):
    """Turn different spellings of a key into one, e.g. "company name" -> "company"."""
    key = words.lower().strip().replace("favorite", "favourite")
    return {"company name": "company", "company peru": "company",
            "peru": "name", "per": "name"}.get(key, key)


def check_fact(key, value):
    """Tidy a fact typed into a form. Raise ValueError if it cannot be saved."""
    key = key_name(re.sub(r"\s+", " ", key or "").strip())
    value = re.sub(r"\s+", " ", value or "").strip()
    if not re.fullmatch(r"[a-z ]{2,30}", key):
        raise ValueError("The name of a fact must be 2 to 30 letters, such as 'favourite colour'.")
    if not value:
        raise ValueError("Type a value to remember.")
    if len(value) > MAX_VALUE:
        raise ValueError(f"The value is too long (at most {MAX_VALUE} characters).")
    return key, value


def check_note(text):
    """Tidy a note typed into a form. Raise ValueError if it cannot be saved."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Type something for the note.")
    if len(text) > MAX_NOTE:
        raise ValueError(f"The note is too long (at most {MAX_NOTE} characters).")
    return text


def save_fact(memory, content):
    """Work out what kind of information this is, save it and confirm."""
    # Tanglish often ends a quoted sentence with "nu": "en peru Sam nu".
    content = re.sub(r"\s+(?:nu|nnu)$", "", content.strip(" ,:"), flags=re.IGNORECASE)
    if not content or content.lower() in ("it", "this", "that"):
        return "What should I remember? Say it like: remember my name is Sam"

    # "can you remember what I told you" is a question, so nothing may be saved.
    if match(r"(?:what|who|when|where|why|how)\b.*", content):
        return memory.summary()
    if content.lower() in ("me", "things", "stuff", "anything", "everything"):
        return "What should I remember? Say it like: remember my name is Sam"

    # Each pattern below tries to pull out a key and a value.
    key = value = None
    if found := match(r"(?:my name is|i am called|call me|(?:en|ennoda) (?:peru|per)) "
                      r"(?P<value>.+)", content):
        key, value = "name", found["value"]
    elif found := match(r"(?:en|ennoda) company(?: peru| name)? (?P<value>.+)", content):
        key, value = "company", found["value"]
    elif found := match(r"my " + KEY + r" (?:is|are) (?:called |named |on )?(?P<value>.+)",
                        content):
        key, value = key_name(found["key"]), found["value"]
    elif (found := match(r"i work (?:at|for) (?P<value>.+)", content)) and \
            found["value"].lower() not in ("night", "nights", "home"):
        key, value = "company", found["value"]
    elif found := (match(r"i (?:really )?(?:like|love|prefer|enjoy) (?P<value>.+)", content)
                   or match(r"(?:enaku|yenaku) (?P<value>.+?) (?:romba )?pidikk?um", content)):
        key, value = "likes", found["value"]
    elif found := match(r"my " + r"(?P<key>[a-z ]{2,30}?)(?: is| are)?", content):
        # "remember my birthday" names a key but gives no value.
        key = key_name(found["key"])
        return f"What is your {key}? Say: remember my {key} is ..."

    if key is None:                       # nothing recognised: keep the sentence as a note
        number = memory.add_note(content)
        return f"Saved as note {number}: {content}"
    if value.lower() in ("enna", "what"):  # a question, not an answer
        return f"What is your {key}? Say: remember my {key} is ..."
    if key == "likes":                    # keep earlier likes and add the new one
        old = memory.get_info("likes")
        if old and value.lower() not in old.lower().split(", "):
            value = f"{old}, {value}"
        elif old:
            value = old
    memory.save_info(key, value)
    return f"Okay, I will remember your {key}: {value}"


def recall(memory, key):
    """Answer a question about one saved key."""
    if key in ("note", "notes", "saved notes"):
        notes = memory.list_notes()
        return "\n".join(f"note {n}: {text}" for n, text in notes) or "You have no notes."
    if key in ("information", "info", "details", "memories", "data"):
        return memory.summary()
    value = memory.get_info(key)
    if value is None:
        return f"I don't have your {key} saved. You can say: remember my {key} is ..."
    return f"Your {key}: {value}"


# Replies that begin like this mean the request was NOT carried out.
NOT_DONE = ("I don't have", "What ", "Which ", "There is no", "I have not saved",
            "Sorry", "This deletes", "You have no")


def handle_command(memory, text):
    """Carry out a memory request and return the reply, or None if it is not one."""
    try:
        return _handle(memory, tidy(text))
    except sqlite3.Error as error:        # locked, damaged or read-only database
        return f"Sorry, I could not use my memory ({error})."


def _handle(memory, text):
    """Check the request types in turn. The order matters."""
    # ---- delete everything: needs a second, explicit confirmation
    if match(DELETE_VERB + r" (?:everything|all(?: my)? memor(?:y|ies))(?P<ok> confirm)?", text):
        if not text.lower().endswith("confirm"):
            return ("This deletes all facts, notes, saved history and feedback. "
                    "To go ahead, type: forget everything confirm")
        memory.clear_all()
        return "I have deleted everything I had saved."

    # ---- Tanglish "don't forget / don't delete / don't change": leave things as they are
    if match(r"(?:en|ennoda) .*(?:marakk?a+dh?a|pann?a+dh?a|ma+th+a+dh?a)", text):
        return "Okay, I will not change anything."

    # ---- update
    if found := match(UPDATE_VERB + " " + NOTE_NUMBER + r"(?: to|:) (?P<value>.+)", text):
        number = int(found["id"])
        if memory.update_note(number, found["value"]):
            return f"Note {number} updated: {found['value']}"
        return f"There is no note {number}."
    found = (match(UPDATE_VERB + r" my " + KEY + r" to (?P<value>.+)", text)
             or match(r"en (?P<key>company peru|company|peru|per|favou?rite \w+|\w+) "
                      r"(?P<value>.+?) (?:nu |nnu )?ma+th+(?:u|unga|idu|iru)", text))
    if found:
        key, value = key_name(found["key"]), found["value"]
        if memory.update_info(key, value):
            return f"Updated your {key}: {value}"
        return f"I don't have your {key} yet. Say: remember my {key} is {value}"
    if match(UPDATE_VERB + r"(?: my [a-z ]+| note(?: \d+)?)?", text):
        return "What should the new value be? Say: update my name to Kumar"

    # ---- delete one item
    if found := match(DELETE_VERB + " " + NOTE_NUMBER, text):
        number = int(found["id"])
        if memory.delete_note(number):
            return f"Note {number} deleted."
        return f"There is no note {number}."
    if match(DELETE_VERB + r"(?: my| a| the)?(?: note)?", text):
        return "What should I delete? Say: forget my name, or delete note 1"
    found = (match(DELETE_VERB + r" my (?P<key>[a-z ]{2,30})", text)
             or match(r"en (?P<key>.+?) (?:maran(?:th|dh)(?:udu|idu|uru|iru)|azhichidu|"
                      r"delete pann(?:u|unga|idu|iru))", text))
    if found:
        key = key_name(found["key"])
        if key in ("note", "notes"):
            return "Which note? Say: delete note 1 (type 'show my notes' to see numbers)"
        if memory.delete_info(key):
            return f"I have forgotten your {key}."
        return f"I don't have your {key} saved."

    # ---- list
    if match(r"(?:show|list|read|display)(?: me)?(?: all)?(?: my| the)?(?: saved)? notes"
             r"|en notes (?:ka+t+u|sollu)", text):
        return recall(memory, "notes")
    if match(r"(?:show|list|display)(?: me)?(?: all)?(?: my| the)?(?: saved)? "
             r"(?:memory|memories|information|info)"
             r"|what (?:do you know about me|have you saved|do you remember(?: about me)?)"
             r"|list everything you remember|ennai (?:pathi|patti) .*(?:theriyum|sollu)\w*", text):
        return memory.summary()

    # ---- recall one fact
    fixed = {r"who am i": "name", r"where do i work": "company",
             r"what do i like": "likes", r"(?:enaku|yenaku) enna pidikk?um": "likes"}
    for pattern, key in fixed.items():
        if match(pattern, text):
            return recall(memory, key)
    found = (match(r"(?:what is|what's|whats|when is|tell me|show me|recall|"
                   r"(?:do|can) you (?:still )?(?:remember|recall|know)) my "
                   r"(?P<key>[a-z ]{2,30}?)(?: called|'s name)?", text)
             or match(r"en (?P<key>[a-z ]{2,30}?) (?:enna|yenna)(?: theriyuma| sollu)?", text))
    # "can you remember my name is Sam" is a save, not a question.
    if found and " is " not in f" {found['key'].lower()} ":
        return recall(memory, key_name(found["key"]))

    # ---- save (only when the user asks for it)
    found = match(SAVE_TANGLISH, text) or match(SAVE_END, text) or match(SAVE_START, text)
    if found:
        return save_fact(memory, found["content"])

    # ---- personal information without a request: do NOT save, explain how to
    if match(r"(?:my (?:name|company(?: name)?) is|my favou?rite [a-z ]+ is|"
             r"i work (?:at|for)|en (?:peru|per)) .+", text):
        return f"I have not saved that. If you want me to, say: remember {text}"
    return None
