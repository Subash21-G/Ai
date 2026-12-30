"""G's feedback system (ARIVITHAI Technologies).

    You mark an answer  ->  stored as 'pending' in SQLite
    You approve it      ->  checked, then 'approved'
    You run 'retrain'   ->  retrain.py adds approved rows and tests a new model

Nothing here trains a model, and nothing reaches training_data.csv without approval.
"""

import re                        # reads the feedback commands

import pandas as pd              # reads the two CSV files

from preprocess import load_data, normalise   # same loading and cleaning as training

LOW_CONFIDENCE = 0.50            # answers below this are queued for review
MAX_QUESTION = 200               # longer text is not a useful training example
INTENT_NAME = r"[a-z][a-z0-9_]{2,30}"
# Messages that may hold personal details are never queued automatically.
PERSONAL = r"\b(?:my|en|ennoda|enaku|password|remember)\b|@|\d{6,}"

COLUMNS = ("id", "created_at", "verdict", "question", "predicted_intent", "confidence",
           "response", "correct_intent", "correct_response", "status", "version")


class FeedbackStore:
    """Reads and writes the 'feedback' table inside the existing memory.db."""

    def __init__(self, memory):
        # memory.py already creates the table and runs parameterised queries safely.
        self.memory = memory

    def add(self, verdict, question, predicted, confidence, response,
            correct_intent=None, correct_response=None):
        """Store one item as 'pending' and return its number."""
        _, _, new_id = self.memory._run(
            """INSERT INTO feedback (created_at, verdict, question, predicted_intent,
                   confidence, response, correct_intent, correct_response, status)
               VALUES (datetime('now', 'localtime'), ?, ?, ?, ?, ?, ?, ?, 'pending')""",
            (verdict, question, predicted, confidence, response,
             correct_intent, correct_response))
        return new_id

    def get(self, number):
        """Return one item as a dictionary, or None."""
        rows, _, _ = self.memory._run(
            f"SELECT {', '.join(COLUMNS)} FROM feedback WHERE id = ?", (number,))
        return dict(zip(COLUMNS, rows[0])) if rows else None

    def items(self, status):
        """Return every item with this status, oldest first."""
        rows, _, _ = self.memory._run(
            f"SELECT {', '.join(COLUMNS)} FROM feedback WHERE status = ? ORDER BY id", (status,))
        return [dict(zip(COLUMNS, row)) for row in rows]

    def correct(self, number, intent, response=None):
        """Record the right answer. The item goes back to 'pending' for approval."""
        self.memory._run(
            """UPDATE feedback SET correct_intent = ?, correct_response = ?,
                   status = 'pending' WHERE id = ?""", (intent, response, number))

    def set_status(self, number, status, version=None):
        """Change pending / approved / rejected / used."""
        self.memory._run("UPDATE feedback SET status = ?, version = ? WHERE id = ?",
                         (status, version, number))

    def approve(self, number, train, test):
        """Check one item and approve it. Return (approved?, message)."""
        item = self.get(number)
        if not item:
            return False, f"There is no feedback #{number}."
        if item["status"] == "used":
            return False, f"#{number} is already part of model {item['version']}."
        # Validate against the training data, the test data and other approvals.
        others = [(i["question"], i["correct_intent"]) for i in self.items("approved")
                  if i["id"] != number]
        ok, answer = check_example(item["question"], item["correct_intent"],
                                   item["correct_response"], train, test, others)
        if not ok:
            return False, f"Not approved: {answer}."
        self.set_status(number, "approved")
        return True, f"#{number} approved: {item['question']!r} -> {item['correct_intent']}."

    def delete(self, number):
        """Remove an item. Return False if it did not exist."""
        _, changed, _ = self.memory._run("DELETE FROM feedback WHERE id = ?", (number,))
        return changed > 0

    def queue_for_review(self, question, predicted, confidence, response):
        """Keep an unanswered or unsure question, once, unless it looks personal."""
        if len(question) > MAX_QUESTION or re.search(PERSONAL, question, re.IGNORECASE):
            return None
        rows, _, _ = self.memory._run("SELECT 1 FROM feedback WHERE question = ?", (question,))
        if rows:                                      # already stored
            return None
        verdict = "unknown" if predicted == "unknown" else "low_confidence"
        return self.add(verdict, question, predicted, confidence, response)


def intent_responses(data):
    """{intent: response} from the training table."""
    return dict(zip(data["intent"], data["response"]))


def check_example(question, intent, response, train, test, others=()):
    """May this become a training row? Return (True, response) or (False, reason).

    `train` and `test` are tables; `others` are (question, intent) already approved.
    """
    key = normalise(question)
    if not key or len(question) > MAX_QUESTION or "\n" in question:
        return False, "the question is empty, too long or has several lines"
    if not intent or not re.fullmatch(INTENT_NAME, intent) or intent == "unknown":
        return False, "it needs a correct intent (see 'feedback intents')"

    known = intent_responses(train)
    if intent in known:
        # One intent has exactly one response, otherwise the data contradicts itself.
        if response and response != known[intent]:
            return False, (f"'{intent}' already replies: {known[intent]!r}. "
                           "A second response would conflict")
        response = known[intent]
    elif not response:
        return False, f"'{intent}' is a new intent, so it needs a response"
    elif response.startswith("tool:"):
        return False, "a new intent cannot run a tool"

    # The test set must stay independent, or the scores would be meaningless.
    if key in set(test["text"].map(normalise)):
        return False, "this sentence is in the independent test set"
    existing = [*zip(train["text"], train["intent"]), *others]
    for text, label in existing:
        if normalise(text) == key:
            if label == intent:
                return False, "duplicate: the training data already has this sentence"
            return False, f"conflict: this sentence is already labelled '{label}'"
    return True, response


class FeedbackCommands:
    """Turns typed commands into actions. agent.py supplies the last answers."""

    def __init__(self, chatbot):
        self.chatbot = chatbot
        self.store = FeedbackStore(chatbot.memory) if chatbot.memory else None
        self.last = []               # what G answered last: one dictionary per step
        self.review = True           # queue unsure questions for review

    def training_data(self):
        """The training and test tables of the current workspace."""
        space = self.chatbot.workspace()
        return load_data(space.data_file), load_data(space.test_file)

    def matches(self, text):
        """Is this a feedback or model command?"""
        return bool(re.match(r"(?:feedback|retrain$|model (?:versions|rollback)|review (?:on|off)$)",
                             text.strip().lstrip("/"), re.IGNORECASE))

    def handle(self, text):
        """Carry out one command and return the reply."""
        command = text.strip().lstrip("/")
        low = command.lower()
        if low in ("review on", "review off"):
            self.review = low.endswith("on")
            return f"Saving unsure questions for review is {low.split()[1]}."
        if not self.store:
            return "Feedback needs the database, which is not available."

        if m := re.fullmatch(r"feedback (correct|wrong)(?: (\d))?(?: (" + INTENT_NAME +
                             r"))?(?:\s*\|\s*(.+))?", command, re.IGNORECASE):
            return self.mark(m[1].lower(), m[2], m[3] and m[3].lower(), m[4])
        if m := re.fullmatch(r"feedback fix (\d{1,9}) (" + INTENT_NAME + r")(?:\s*\|\s*(.+))?",
                             command, re.IGNORECASE):
            if not self.store.get(int(m[1])):
                return f"There is no feedback #{m[1]}."
            self.store.correct(int(m[1]), m[2].lower(), m[3])
            return f"#{m[1]} now says intent '{m[2].lower()}'. Type: feedback approve {m[1]}"
        if m := re.fullmatch(r"feedback (approve|reject|show|delete) (\d{1,9})( confirm)?", low):
            return self.review_item(m[1], int(m[2]), bool(m[3]))
        if low == "feedback intents":
            train, _ = self.training_data()
            return "Intents: " + ", ".join(sorted(intent_responses(train)))
        if low in ("feedback", "feedback list"):
            return self.listing()
        if low == "retrain" or low.startswith("model "):
            return self.model_command(low)
        return ("Feedback commands: feedback correct | feedback wrong <intent> | feedback list | "
                "feedback approve <n> | feedback reject <n> | retrain")

    def mark(self, verdict, step, intent, response):
        """'feedback correct' or 'feedback wrong' about the last answer."""
        if not self.last:
            return "There is no answer to give feedback on yet."
        if len(self.last) > 1 and not step:
            return f"That answer had {len(self.last)} steps. Say which: feedback {verdict} 1"
        position = int(step or 1) - 1
        if not 0 <= position < len(self.last):
            return "That step number does not exist."
        number, intent = self.record(self.last[position], verdict == "correct", intent, response)
        if intent:
            return (f"Saved feedback #{number} (pending, intent '{intent}'). "
                    f"To use it for training: feedback approve {number}")
        return (f"Saved feedback #{number}. To use it for training, give the right intent: "
                f"feedback fix {number} <intent>")

    def record(self, item, correct, intent=None, response=None):
        """Store one verdict about an answer. Return (number, correct intent or None)."""
        if correct:
            train, _ = self.training_data()
            # Only a real intent of the model can later become a training example.
            intent = item["intent"] if item["intent"] in intent_responses(train) else None
        # The same question may already be queued automatically; your verdict replaces it.
        self.store.memory._run(
            """DELETE FROM feedback WHERE question = ? AND status = 'pending'
                   AND correct_intent IS NULL AND verdict IN ('unknown', 'low_confidence')""",
            (item["question"],))
        number = self.store.add("correct" if correct else "incorrect", item["question"],
                                item["intent"], item["confidence"], item["response"],
                                intent, response)
        return number, intent

    def review_item(self, action, number, confirmed):
        """Approve, reject, show or delete one stored item."""
        item = self.store.get(number)
        if not item:
            return f"There is no feedback #{number}."
        if action == "show":
            return "\n".join(f"  {name}: {value}" for name, value in item.items())
        if action == "delete":
            if not confirmed:
                return f"To delete it, type: feedback delete {number} confirm"
            self.store.delete(number)
            return f"Feedback #{number} deleted."
        if item["status"] == "used":
            return f"#{number} is already part of model {item['version']}."
        if action == "reject":
            self.store.set_status(number, "rejected")
            return f"#{number} rejected. It will not be used."
        ok, message = self.store.approve(number, *self.training_data())
        return f"{message} Type 'retrain' when you are ready." if ok else message

    def listing(self):
        """Show what is waiting for you."""
        lines = []
        for status in ("pending", "approved"):
            for i in self.store.items(status):
                sure = "-" if i["confidence"] is None else f"{i['confidence']:.2f}"
                lines.append(f"  #{i['id']} {status:8} {i['verdict']:14} {i['question']!r} "
                             f"model={i['predicted_intent']} {sure} "
                             f"correct={i['correct_intent'] or '?'}")
        return "\n".join(lines) or "Nothing is waiting for review."

    def model_command(self, low):
        """retrain, model versions, model rollback [v001]."""
        # Imported here because retrain.py also imports this file.
        import retrain

        space = self.chatbot.workspace()
        if low == "model versions":
            return retrain.describe_versions(space)
        if low == "retrain":
            _, message = retrain.retrain(self.store, space)
        elif m := re.fullmatch(r"model rollback(?: (v\d{3}))?", low):
            _, message = retrain.rollback(self.store, space, m[1])
        else:
            return "Say: model versions, or model rollback v001"
        self.chatbot.reload()        # use the new files at once, without restarting G
        return message
