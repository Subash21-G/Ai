"""Test feedback -> approval -> retraining -> rollback on COPIES of the model and data.

    venv\\Scripts\\python.exe test_feedback.py

Your real training_data.csv, model and memory.db are never changed.
The feedback below is made-up test input, not real user feedback.
"""

import re
import shutil
import sys
import tempfile
from pathlib import Path

import retrain
from agent import Agent
from brain import MODEL_FILE, Brain
from main import Chatbot
from memory import Memory
from preprocess import DATA_DIR, DATA_FILE, load_data, normalise

results = []

# Example corrections: (what the user typed, the intent it should have had)
CORRECTIONS = [
    ("vanakkam nanba", "greeting"), ("vanakkam G", "greeting"), ("vanakkam sir", "greeting"),
    ("un name enna", "identity_name"), ("unga name sollunga", "identity_name"),
    ("un peru sollu", "identity_name"), ("nee yaru pa", "identity_name"),
    ("epdi da irukka", "wellbeing_ask"), ("nalama irukkiya", "wellbeing_ask"),
    ("saukyama irukkeengala", "wellbeing_ask"), ("epdi pogudhu", "wellbeing_ask"),
    ("unnai create pannathu yaaru", "creator"), ("unnoda creator yaru", "creator"),
    ("poren bye", "goodbye"), ("sari naan kilambaren", "goodbye"), ("apram pakalam", "goodbye"),
    ("enaku bore adikudhu", "user_feeling_bad"), ("romba kashtama iruku", "user_feeling_bad"),
    ("I am feeling really anxious", "user_feeling_bad"),
    ("today was awful for me", "user_feeling_bad"),
]


def check(label, passed, extra=""):
    results.append(bool(passed))
    print(f"[{'PASS' if passed else 'FAIL'}] {label}" + ("" if passed else f"  -> {extra!r}"))


def say(agent, text, wanted):
    """Send a message or command to the agent and check the reply."""
    reply, _ = agent.handle(text)
    print(f"\n  You: {text}\n  G  : " + reply.replace("\n", "\n       "))
    check(repr(text), re.search(wanted, reply, re.DOTALL), reply)
    return reply


def number_in(reply):
    """The feedback number mentioned in a reply such as 'Saved feedback #3'."""
    return int(re.search(r"#(\d+)", reply)[1])


def main():
    real = {path: retrain.fingerprint(path)
            for path in (MODEL_FILE, DATA_FILE, DATA_DIR / "test_data.csv")}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / "models").mkdir()
        space = retrain.Workspace(root / "models" / "intent_model.joblib",
                                  root / "training_data.csv", DATA_DIR / "test_data.csv")
        shutil.copy2(MODEL_FILE, space.model_file)
        shutil.copy2(DATA_FILE, space.data_file)
        original = (retrain.fingerprint(space.model_file), retrain.fingerprint(space.data_file))

        def files():
            return (retrain.fingerprint(space.model_file), retrain.fingerprint(space.data_file))

        memory = Memory(root / "memory.db")
        brain = Brain(memory=memory, model_file=space.model_file, data_file=space.data_file)
        bot = Chatbot(brain, memory, folder=root / "files")
        agent = Agent(bot, show_logs=False)
        bot.agent = agent
        store = agent.feedback.store

        print("=== 1. Unsure questions are queued, personal ones are not ===")
        say(agent, "who won the cricket match", "can't do|don't understand")
        say(agent, "my password is 12345678", ".")
        queued = [item["question"] for item in store.items("pending")]
        check("unknown question was queued", "who won the cricket match" in queued, queued)
        check("personal message was not queued", not any("password" in q for q in queued), queued)

        print("\n=== 2. Marking answers ===")
        say(agent, "what time is it", "local time")
        say(agent, "feedback correct", r"pending, intent 'get_time'")
        say(agent, "see you soon my pal", ".")
        number = number_in(say(agent, "feedback wrong goodbye", "Saved feedback #"))
        item = store.get(number)
        check("stored question, predicted intent, confidence and response",
              item["question"] == "see you soon my pal" and item["predicted_intent"]
              and item["response"] and item["correct_intent"] == "goodbye", item)
        say(agent, "calculate 2 plus 2 and tell me about python", "Completed 2 of 2")
        say(agent, "feedback wrong greeting", "Say which")
        say(agent, "feedback list", "pending")

        print("\n=== 3. Manual approval and validation ===")

        def attempt(question, intent, response, wanted, label):
            new = store.add("incorrect", question, "unknown", 0.1, "-", intent, response)
            reply = agent.feedback.handle(f"feedback approve {new}")
            check(f"{label}: {reply}", re.search(wanted, reply), reply)
            store.delete(new)

        attempt("hello", "greeting", None, "duplicate", "already in training data")
        attempt("Hello!", "goodbye", None, "conflict", "same sentence, other intent")
        attempt("what time do you have?", "get_time", None, "test set", "test sentence")
        attempt("good day", "no_such_intent", None, "needs a response", "new intent, no reply")
        attempt("good day", "greeting", "Yo!", "conflict", "second reply for one intent")
        attempt("???", "greeting", None, "empty", "empty question")
        say(agent, "feedback approve 999", "no feedback #999")
        check("nothing reached the CSV or model", files() == original)
        say(agent, "retrain", "Nothing to retrain")

        print("\n=== 4. Approve corrections, then retrain from the chat ===")
        for question, intent in CORRECTIONS:
            new = store.add("incorrect", question, "unknown", 0.1, "-", intent)
            reply = agent.feedback.handle(f"feedback approve {new}")
            if "approved" not in reply:
                print(f"  {question!r}: {reply}")
        approved = len(store.items("approved"))
        check(f"{approved} of {len(CORRECTIONS)} corrections approved",
              approved == len(CORRECTIONS), approved)
        probes = ["vanakkam machan", "epdi irukkinga", "naan poren", "un name sollu"]
        before = [brain.predict(p) for p in probes]
        check("approval alone changes nothing", files() == original)
        old_model = brain.model
        say(agent, "retrain", "New model v002 is active")
        check("model and data were replaced", files() != original)
        check("same chatbot now uses the new model (no restart)", brain.model is not old_model)
        check("rows added to the CSV", len(load_data(space.data_file)) == 300 + approved)
        test_keys = set(load_data(space.test_file)["text"].map(normalise))
        added = load_data(space.data_file).iloc[300:]["text"].map(normalise)
        overlap = test_keys & set(added)
        check("no test sentence was added to the training data", not overlap, overlap)
        for name in ("confusion_old.png", "confusion_new.png"):
            image = space.model_file.parent / name
            check(f"{name} was drawn with Matplotlib",
                  image.exists() and image.read_bytes().startswith(b"\x89PNG"))

        print("\n  Sentences that were NOT in any feedback (intent, confidence):")
        for probe, old in zip(probes, before):
            new = brain.predict(probe)
            print(f"    {probe!r:22} before {old[0]:14} {old[1]:.2f}   after {new[0]:14} {new[1]:.2f}")

        print("\n=== 5. Versions and rollback ===")
        say(agent, "model versions", r"v001.*original model.*\* v002")
        say(agent, "model rollback", "Rolled back to v001")
        check("original model and data restored exactly", files() == original)
        check("feedback is 'approved' again", len(store.items("approved")) == approved)
        say(agent, "model rollback v009", "no version v009")

        print("\n=== 6. A bad update is rejected ===")
        for item in store.items("approved"):
            store.set_status(item["id"], "rejected")
        for tail in ("friend", "buddy", "mate", "there pal", "G my friend", "dear", "sir",
                     "everyone", "again G", "my G"):
            for head in ("hello", "hi", "hey"):
                new = store.add("incorrect", f"{head} {tail}", "greeting", 0.9, "-", "goodbye")
                agent.feedback.handle(f"feedback approve {new}")
        print(f"  approved {len(store.items('approved'))} greetings mislabelled as 'goodbye'")
        replaced, message = retrain.retrain(store, space)
        check("bad model was rejected", not replaced and "REJECTED" in message, message)
        check("active model and data untouched", files() == original)

        print("\n=== 7. Failing regression tests also block replacement ===")
        for item in store.items("approved"):
            store.set_status(item["id"], "rejected")
        for question, intent in CORRECTIONS:
            agent.feedback.handle(
                f"feedback approve {store.add('incorrect', question, 'unknown', 0.1, '-', intent)}")
        real_tests = retrain.run_regression_tests
        retrain.run_regression_tests = lambda *args: ["test_agent.py (simulated failure)"]
        replaced, message = retrain.retrain(store, space, log=lambda line: None)
        retrain.run_regression_tests = real_tests
        check("rejected when a test fails", not replaced and "regression tests failed" in message,
              message)
        check("still untouched", files() == original)

        print("\n=== 8. Damaged backup and new intents ===")
        backup = space.versions / "v001" / "training_data.csv"
        saved = backup.read_bytes()
        backup.write_bytes(saved + b"x,y,z\n")
        replaced, message = retrain.rollback(store, space, "v001")
        check("altered backup is not restored", not replaced and "altered" in message, message)
        backup.write_bytes(saved)
        for item in store.items("approved"):
            store.set_status(item["id"], "rejected")
        new = store.add("incorrect", "what is java", "unknown", 0.15, "-",
                        "knowledge_java", "Java is a programming language.")
        say(agent, f"feedback approve {new}", "approved")
        lines = []
        replaced, message = retrain.retrain(store, space, log=lines.append)
        check("new intent with 1 example is held back",
              not replaced and any("holding back" in line for line in lines), lines)
        say(agent, f"feedback delete {new}", "confirm")
        say(agent, f"feedback delete {new} confirm", "deleted")
        say(agent, "forget everything", "history and feedback")
        say(agent, "yes", "deleted everything")
        check("forget everything also removes feedback", store.items("pending") == [])

    print("\n=== Your real files ===")
    check("real model, training data and test data unchanged",
          all(retrain.fingerprint(path) == code for path, code in real.items()))
    print(f"\nRESULT: {sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
