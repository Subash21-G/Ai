"""Test G's brain. Nothing here trains or changes the model.

    venv\\Scripts\\python.exe test_brain.py                   chat and see predictions
    venv\\Scripts\\python.exe test_brain.py --report          run all the tests
    venv\\Scripts\\python.exe test_brain.py --threshold 0.5   be more cautious
"""

import argparse     # reads --report and --threshold from the command line
import hashlib      # makes a fingerprint of a file, to prove it did not change

import pandas as pd                                   # reads the test CSV
from sklearn.metrics import precision_recall_fscore_support   # calculates the scores

from brain import CONFIDENCE_THRESHOLD, MODEL_FILE, UNKNOWN, Brain
from preprocess import DATA_DIR, normalise

# The test sentences are kept apart from the training file.
TEST_FILE = DATA_DIR / "test_data.csv"

# Each entry is (message, the intent we hope for). "unknown" means G should refuse.
SAMPLES = {
    "English": [
        ("hey G, good evening to you", "greeting"),
        ("could you tell me your name please", "identity_name"),
        ("who are you?", "identity_name"),
        ("what's the time right now", "get_time"),
        ("what date is it today", "get_date"),
        ("can you work out 67 * 4", "calculate"),
        ("who was it that built you", "creator"),
        ("can you explain what python is", "knowledge_python"),
        ("please remember that I love mango", "memory_save"),
        ("ok goodbye then", "goodbye"),
    ],
    "Tanglish": [
        ("vanakkam", "greeting"),
        ("un peru enna?", "identity_name"),
        ("enna time aachu?", "get_time"),
        ("inniku enna date?", "get_date"),
        ("5 plus 3 evlo?", "calculate"),
        ("unna yaaru create pannanga?", "creator"),
        ("eppadi irukka?", "wellbeing_ask"),
        ("python na enna?", "knowledge_python"),
        ("en peru Sam nu nyabagam vechuko", "memory_save"),
        ("poitu varen", "goodbye"),
    ],
    "Spelling mistakes": [
        ("helo", "greeting"),
        ("whats yuor name", "identity_name"),
        ("wat is the tiem", "get_time"),
        ("tell me todays dtae", "get_date"),
        ("who creted you", "creator"),
        ("waht is pyhton", "knowledge_python"),
        ("explain machin lerning", "knowledge_ml"),
        ("goodby", "goodbye"),
        ("how are yuo", "wellbeing_ask"),
        ("calculte 12 + 8", "calculate"),
        ("rember that i like tea", "memory_save"),
        ("what is artifical inteligence", "knowledge_ai"),
    ],
    "Unknown questions": [
        ("what is the capital of france", UNKNOWN),
        ("who won the cricket match", UNKNOWN),
        ("book me a train ticket", UNKNOWN),
        ("play some music", UNKNOWN),
        ("send an email to my boss", UNKNOWN),
        ("how do I cook rice", UNKNOWN),
        ("what is the price of gold", UNKNOWN),
        ("asdfgh qwerty zxcv", UNKNOWN),
        ("12345", UNKNOWN),
    ],
    "Empty input": [
        ("", UNKNOWN),
        ("     ", UNKNOWN),
        ("?!.", UNKNOWN),
    ],
}


def fingerprint(path):
    """Return a short code that changes if even one byte of the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_brain(threshold):
    """Check that the model file exists and loads, and say so."""
    try:
        brain = Brain(threshold=threshold)
    except (FileNotFoundError, ValueError) as error:
        # Stop with the message instead of a long error listing.
        raise SystemExit(error)
    except Exception as error:
        # Any other failure means the file is damaged or from another version.
        raise SystemExit(f"Could not load the model ({error}). Run train.py again.")
    print(f"Model file : {MODEL_FILE} ({MODEL_FILE.stat().st_size:,} bytes)")
    print(f"Loaded     : yes, {len(brain.model.classes_)} intents, "
          f"{len(brain.words)} known words")
    print(f"Threshold  : {brain.threshold}")
    return brain


def chat(brain):
    """Keep asking for a message and show what the brain makes of it."""
    print("\nType a question, or /quit to stop.")
    while True:                                     # repeat until we 'break'
        try:
            text = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):       # Ctrl+Z or Ctrl+C also stops
            break
        if text.strip().lower() == "/quit":
            break
        understood, ranked = brain.rank(text)
        if not ranked:                              # nothing left after cleaning
            print("G: Please type a question.")
            continue                                # go back and ask again
        intent, confidence = brain.predict(text)
        if understood != normalise(text):           # a spelling was corrected
            print(f"  read as    : {understood}")
        print(f"  intent     : {intent}")
        print(f"  confidence : {confidence:.2f}")
        # Show the three strongest guesses, which helps explain mistakes.
        print("  top guesses: " + ", ".join(f"{i} {p:.2f}" for i, p in ranked[:3]))
        print(f"G: {brain.reply(intent)}")


def run_samples(brain):
    """Try the hand-written sentences and count how many behave as hoped."""
    for group, samples in SAMPLES.items():
        print(f"\n=== {group} ===")
        correct = 0
        for text, expected in samples:
            intent, confidence = brain.predict(text)
            correct += intent == expected           # True counts as 1, False as 0
            mark = "ok" if intent == expected else "XX"
            # On a mistake, also show what we hoped for.
            note = "" if intent == expected else f"   expected {expected}"
            print(f"{mark} {text!r:36} -> {intent:22} {confidence:.2f}{note}")
        print(f"Correct: {correct} of {len(samples)}")


def evaluate(brain):
    """Measure the brain on the independent test file and list every mistake."""
    test = pd.read_csv(TEST_FILE, dtype=str)

    # First the model alone: cleaned text, no spelling fix, no threshold.
    raw = brain.model.predict(test["text"].map(normalise))
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["intent"], raw, average="macro", zero_division=0)
    print(f"\n=== Independent test file: {len(test)} rows ===")
    print(f"Model alone : accuracy {(raw == test['intent']).mean():.3f}, "
          f"macro precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")

    # Then the whole brain, exactly as it would behave in a chat.
    results = [brain.predict(text) for text in test["text"]]
    test["predicted"] = [intent for intent, _ in results]
    test["confidence"] = [confidence for _, confidence in results]

    right = test["predicted"] == test["intent"]
    refused = test["predicted"] == UNKNOWN
    wrong = ~right & ~refused                       # answered, but with the wrong intent
    print(f"Whole brain : {right.sum()} right, {wrong.sum()} wrong, "
          f"{refused.sum()} refused (accuracy {right.mean():.3f})")

    for title, rows in (("Wrong answers", test[wrong]), ("Refused", test[refused])):
        print(f"\n{title}:")
        # itertuples goes through the table one row at a time.
        for row in rows.itertuples():
            print(f"  {row.text!r:42} true={row.intent:22} "
                  f"got={row.predicted:22} {row.confidence:.2f}")


def main():
    """Read the options, load the model, then run the tests or the chat."""
    parser = argparse.ArgumentParser(description="Test G's brain.")
    parser.add_argument("--report", action="store_true", help="run all the tests")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD,
                        help="minimum confidence, from 0 to 1")
    args = parser.parse_args()

    brain = load_brain(args.threshold)
    if not args.report:
        chat(brain)
        return

    before = fingerprint(MODEL_FILE)
    run_samples(brain)
    evaluate(brain)
    print(f"\nModel file unchanged by testing: {fingerprint(MODEL_FILE) == before}")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
