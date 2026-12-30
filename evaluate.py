"""Load the saved model and test it. Nothing in this file trains or changes the model.

    venv\\Scripts\\python.exe evaluate.py
"""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from brain import UNKNOWN, Brain
from preprocess import DATA_FILE, normalise

TEST_FILE = DATA_FILE.parent / "test_data.csv"

# (message, the intent we hope for). "unknown" means G should refuse to guess.
SAMPLES = {
    "English": [
        ("hey G, good evening to you", "greeting"),
        ("could you tell me your name please", "identity_name"),
        ("what's the time right now", "get_time"),
        ("what date is it today", "get_date"),
        ("can you work out 67 * 4", "calculate"),
        ("who was it that built you", "creator"),
        ("can you explain what python is", "knowledge_python"),
        ("please remember that I love mango", "memory_save"),
        ("ok goodbye then", "goodbye"),
        ("book me a train ticket", UNKNOWN),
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
}


def show_samples(brain):
    for language, samples in SAMPLES.items():
        print(f"\n=== {language} samples (threshold {brain.threshold}) ===")
        correct = 0
        for text, expected in samples:
            intent, confidence = brain.predict(text)
            correct += intent == expected
            mark = "ok " if intent == expected else "XX "
            print(f"{mark}{text!r:38} -> {intent:22} {confidence:.2f}   expected {expected}")
        print(f"Correct: {correct} of {len(samples)}")


def evaluate_test_file(brain):
    test = pd.read_csv(TEST_FILE, dtype=str)
    cleaned = test["text"].map(normalise)

    # The model's best guess for every row, ignoring the threshold.
    guesses = brain.model.predict(cleaned)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["intent"], guesses, average="macro", zero_division=0)
    print(f"\n=== Independent test file: {len(test)} rows ===")
    print(f"Accuracy {accuracy_score(test['intent'], guesses):.3f}   "
          f"macro precision {precision:.3f}   macro recall {recall:.3f}   macro F1 {f1:.3f}")

    # The same rows with the threshold applied, as in a real chat.
    answers = test["text"].map(lambda text: brain.predict(text)[0])
    answered = answers != UNKNOWN
    print(f"With threshold {brain.threshold}: answered {answered.sum()}, "
          f"correct {(answers[answered] == test['intent'][answered]).sum()}, "
          f"refused {(~answered).sum()}")


def show_learned_words(brain, intents=("get_time", "goodbye", "creator"), top=5):
    """The classifier keeps one weight per feature per intent; list the largest."""
    names = brain.model.named_steps["tfidf"].get_feature_names_out()
    classifier = brain.model.named_steps["classifier"]
    print("\n=== Words the model learned to link with an intent ===")
    for intent in intents:
        weights = classifier.coef_[list(classifier.classes_).index(intent)]
        words = [(weight, name[6:]) for weight, name in zip(weights, names)
                 if name.startswith("word__")]
        best = sorted(words, reverse=True)[:top]
        print(f"{intent:9}: " + ", ".join(f"{word!r} {weight:+.2f}" for weight, word in best))


def main():
    # Brain() only loads models/intent_model.joblib; it never calls fit().
    brain = Brain()
    show_samples(brain)
    evaluate_test_file(brain)
    show_learned_words(brain)


if __name__ == "__main__":
    main()
