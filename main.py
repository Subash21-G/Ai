"""Chat with G in the terminal. Loads the trained model; never trains it.

    venv\\Scripts\\python.exe main.py

How one message is handled:
    1. commands (help, history, clear, exit)
    1b. tool and memory requests with clear wording go to tools.py
    2. clean the text; if a Tanglish phrase is found, swap in its English meaning
    3. exact example in the dataset?  use its intent
    4. otherwise ask the model (brain.py) for intent and confidence
    5. safety checks on the model's answer
    6. show the response for that intent, and remember the turn until G is closed

Turns are written to disk only after "history on".
"""

import argparse  # reads the --db option
import os        # used to clear the screen
import sqlite3   # only needed here to recognise database errors
import sys       # used to check whether we are in a real terminal

from agent import Agent                         # plans and runs multi-step requests
from brain import UNKNOWN, Brain                # the trained model and the responses
from memory import DB_FILE, Memory              # permanent memory
from preprocess import load_data, normalise     # the same cleaning used in training
from retrain import Workspace                     # where the model and data files are
from tools import FILES_DIR, ToolBox            # calculator, date, time, files...

# Tanglish phrase -> English sentence with the same meaning. Add your own lines here.
# The model was trained on English, so this table is how G follows these phrases.
TANGLISH = {
    "vanakkam": "hello",
    "un peru enna": "what is your name",
    "unga peru enna": "what is your name",
    "nee yaaru": "who are you",
    "unna yaaru": "who created you",
    "unnai yaaru": "who created you",
    "eppadi irukka": "how are you",
    "eppadi irukeenga": "how are you",
    "epdi irukka": "how are you",
    "nalla iruken": "i am fine",
    "nalla illa": "i am not feeling well",
    "kashtama irukku": "i am sad",
    "enna pannuva": "what can you do",
    "mani enna": "what time is it",
    "time enna": "what time is it",
    "date enna": "what is the date today",
    "nyabagam vechuko": "remember that",
    "poitu varen": "bye",
}

# A fact or creator reply is only allowed if the message names its subject.
# Without this, "what is java" could be answered with the Python definition.
REQUIRED_WORDS = {
    "knowledge_python": {"python"},
    "knowledge_ai": {"ai", "artificial", "intelligence"},
    "knowledge_ml": {"ml", "machine", "machines", "learning"},
    "knowledge_computer": {"computer", "computers", "pc"},
    "knowledge_internet": {"internet"},
    "creator": {"you", "your", "creator", "maker"},
}

# Words that show how the user feels, used to stop a cheerful reply to a sad message.
SAD_WORDS = {"sad", "anxious", "awful", "terrible", "down", "stressed", "tired",
             "upset", "lonely", "worried", "bad", "not"}
HAPPY_WORDS = {"happy", "great", "awesome", "fine", "good", "cheerful",
               "wonderful", "fantastic"}
# Words so clearly unhappy that they outweigh whatever else the model guessed.
STRONG_SAD_WORDS = {"sad", "anxious", "awful", "terrible", "stressed", "upset",
                    "lonely", "worried"}

HELP_TEXT = """Commands:
  help     show this help and the tools
  history  show this conversation
  logs on | logs off   show or hide the agent's steps
  clear    erase the temporary history and the screen
  exit     close G
Saved conversation (off unless you switch it on):
  history on | history off | history saved | history delete
Memory:
  remember my name is Sam      what is my name       update my name to Kumar
  forget my name               save a note: ...      show my notes
  update note 1 to ...         delete note 1         what do you know about me
  forget everything            en peru Sam nu nyabagam vechuko
Feedback and retraining (nothing is trained without your approval):
  feedback correct             feedback wrong <intent>    feedback intents
  feedback list                feedback approve <n>       feedback reject <n>
  retrain                      model versions             model rollback v001
  review on | review off       (saving unsure questions for review)
Several tasks at once (up to 5):
  calculate 500 plus 200 and save the result
  read sales.csv and calculate total sales
  retrieve my saved name and display it
You can ask about me, say how you feel, or ask what Python, AI, machine learning,
a computer or the internet is. English works best; some Tanglish phrases work."""


def translate_tanglish(cleaned):
    """Return the English sentence for a known Tanglish phrase, or None."""
    # Spaces on both sides make sure only whole words match.
    padded = f" {cleaned} "
    for phrase, english in TANGLISH.items():
        if f" {phrase} " in padded:
            return english
    return None


def safety_check(intent, words):
    """Correct or refuse a model answer that clearly does not fit the words used."""
    # A clearly unhappy message about oneself, unless it is something to remember.
    if (words & STRONG_SAD_WORDS and not words & {"you", "your"}
            and intent != "memory_save"):
        return "user_feeling_bad"
    # If this intent needs a subject word and none is present, refuse.
    # '&' gives the words that are in both sets; an empty result counts as False.
    if intent in REQUIRED_WORDS and not words & REQUIRED_WORDS[intent]:
        return UNKNOWN
    # The model said "happy" but the message has a sad word or "not".
    if intent == "user_feeling_good" and words & SAD_WORDS:
        return "user_feeling_bad"
    # The model said "sad" but the message has only happy words.
    if intent == "user_feeling_bad" and words & HAPPY_WORDS and not words & SAD_WORDS:
        return "user_feeling_good"
    return intent


class Chatbot:
    """One conversation: the brain, the dataset examples and the temporary history."""

    def __init__(self, brain, memory=None, folder=FILES_DIR):
        """Set up the brain, memory and tools, an empty history and the examples."""
        self.brain = brain
        self.memory = memory
        self.tools = ToolBox(memory, folder)
        # brain.reply() uses the tools when the model asks for one.
        brain.tools = self.tools
        # Becomes True only when the user types "history on".
        self.save_history = False
        # The web app sets this so saved turns are grouped into conversations.
        self.chat_id = None
        # A list held in memory only, so it disappears when the program closes.
        self.history = []
        # main() replaces these with the agent; tests may use respond() directly.
        self.agent = None
        self.responder = self.respond
        self.load_examples()

    def load_examples(self):
        """Index the dataset examples and note when the files were last changed."""
        data = load_data(self.brain.data_file).dropna(subset=["text", "intent"])
        # Lookup table: cleaned example sentence -> its intent.
        self.examples = dict(zip(data["text"].map(normalise), data["intent"]))
        self.stamp = self.file_times()

    def file_times(self):
        """When the model and the dataset were last written."""
        return (self.brain.model_file.stat().st_mtime_ns, self.brain.data_file.stat().st_mtime_ns)

    def reload(self):
        """Load the current model and data again, without restarting G."""
        self.brain.load()
        self.load_examples()

    def refresh(self):
        """Reload only if the files changed, for example after retrain.py elsewhere."""
        try:
            if self.file_times() != self.stamp:
                self.reload()
                print("  (a changed model was loaded)")
        except Exception as error:
            # Keep using the model already in memory.
            print(f"  (could not reload the model: {type(error).__name__})")

    def workspace(self):
        """The files this chatbot is using."""
        return Workspace(self.brain.model_file, self.brain.data_file)

    def understand(self, text):
        """Return (intent, confidence, note). Confidence is None for non-model answers."""
        cleaned = normalise(text)
        english = translate_tanglish(cleaned)
        note = f"Tanglish for '{english}'" if english else ""
        # Use the English meaning if there is one, otherwise the user's own text.
        message = english or cleaned

        # A sentence that is in the dataset has a known intent; no guessing needed.
        if message in self.examples:
            return self.examples[message], None, note or "dataset example"

        # brain.predict applies the confidence threshold and returns 'unknown' below it.
        intent, confidence = self.brain.predict(message)
        # brain.rank also tells us the words after any spelling correction.
        understood, _ = self.brain.rank(message)
        if understood != message:
            note = f"read as '{understood}'"
        checked = safety_check(intent, set(understood.split()))
        if checked != intent:
            note = f"model said {intent}, changed by safety check"
        return checked, confidence, note

    def respond(self, text):
        """Return (reply, details) for one message and add the turn to the history."""
        if not normalise(text):
            # Nothing to understand, so nothing is added to the history.
            return "Please type a message.", ""
        # Clear tool and memory requests are handled by rules; None means neither.
        found = self.tools.handle(text)
        if found is not None:
            reply, name = found
            details = f"[tool: {name}]"
        else:
            intent, confidence, note = self.understand(text)
            reply = self.brain.reply(intent, text)
            # Show a number only when the model really produced one.
            score = "" if confidence is None else f" {confidence:.2f}"
            details = f"[{intent}{score}" + (f" | {note}" if note else "") + "]"

        self.remember_turn(text, reply)
        return reply, details

    def remember_turn(self, text, reply):
        """Add a turn to temporary memory, and to disk only if switched on."""
        self.history.append((text, reply))
        if self.memory and self.save_history:
            self.memory.add_history(text, reply, self.chat_id)

    def history_command(self, word):
        """Control the conversation history that is stored on disk."""
        if not self.memory:
            print("G: Permanent memory is not available.")
        elif word == "history on":
            self.save_history = True
            print("G: From now until you close G, this conversation is saved to disk.")
        elif word == "history off":
            self.save_history = False
            print("G: I have stopped saving the conversation.")
        elif word == "history delete":
            self.memory.delete_history()
            print("G: Saved conversation history deleted.")
        else:                                      # "history saved"
            turns = self.memory.list_history()
            if not turns:
                print("G: No conversation has been saved.")
            for when, you, g in turns:
                print(f"[{when}] You: {you}\n    G  : {g}")

    def command(self, text):
        """Carry out a command. Return False to stop, True if done, None if not one."""
        # Ignore capitals, outer spaces and a leading slash.
        word = text.strip().lower().lstrip("/")
        # With the agent, deleting saved history needs a yes/no confirmation first.
        if word == "history delete" and self.agent:
            return None
        if self.agent and word in ("logs on", "logs off"):
            self.agent.show_logs = word == "logs on"
            print(f"G: Agent logs are {word[5:]}.")
            return True
        if word in ("exit", "quit"):
            print("G: Goodbye! Have a nice day.")
            return False
        if word == "help":
            print(HELP_TEXT)
            print(self.tools.run("help"))
        elif word in ("history on", "history off", "history saved", "history delete"):
            self.history_command(word)
        elif word == "clear":
            self.history.clear()
            if self.agent:
                self.agent.reset()        # forget follow-up context too
            # Clear the screen only in a real terminal, not when input is piped in.
            if sys.stdout.isatty():
                os.system("cls" if os.name == "nt" else "clear")
            print("G: Conversation cleared.")
        elif word == "history":
            if not self.history:
                print("G: There is no conversation history yet.")
            for number, (you, g) in enumerate(self.history, start=1):
                print(f"{number}. You: {you}\n   G  : {g}")
        else:
            return None          # an ordinary message, not a command
        return True

    def run(self):
        """The conversation loop."""
        print("=" * 60)
        print("  G - your offline assistant.  Type 'help' or 'exit'.")
        if self.agent and self.agent.feedback.review:
            print("  Questions I am unsure about are saved for review ('review off').")
        print("=" * 60)
        while True:
            try:
                text = input("\nYou: ")
                result = self.command(text)
                if result is False:
                    break
                if result is None:
                    reply, details = self.responder(text)
                    print(f"G: {reply}")
                    if details:
                        print(f"   {details}")
            except (EOFError, KeyboardInterrupt):     # Ctrl+Z or Ctrl+C
                print("\nG: Goodbye!")
                break
            except Exception as error:
                # One failed message must not close the whole chat.
                print(f"G: Sorry, something went wrong ({type(error).__name__}: {error}).")


def main():
    """Open the memory, load the model (no training) and start chatting."""
    parser = argparse.ArgumentParser(description="Chat with G.")
    parser.add_argument("--db", default=DB_FILE, help="memory database file")
    args = parser.parse_args()
    try:
        memory = Memory(args.db)
    except (sqlite3.Error, OSError) as error:
        # G can still chat if the database is unusable.
        print(f"Warning: permanent memory is off ({error}).")
        memory = None
    try:
        chatbot = Chatbot(Brain(memory=memory), memory)
    except Exception as error:
        # For example: the model or the CSV file is missing or damaged.
        raise SystemExit(f"G could not start: {error}")
    chatbot.agent = Agent(chatbot)
    chatbot.responder = chatbot.agent.handle
    chatbot.run()


if __name__ == "__main__":
    main()
